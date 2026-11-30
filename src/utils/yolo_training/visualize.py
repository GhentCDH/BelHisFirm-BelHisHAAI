"""Test one or more YOLO layout models on a random sample of scanned pages and save every page with its
detected regions drawn on it, to check the models by eye. Detection goes through the pipeline's own
VisionAnalyzer.detect_layout, so the boxes are exactly the ones the pipeline keeps, with its confidence
thresholds (see ConfigParameter.yolo_confidence and yolo_label_confidence).

Every page is also checked for missed text with src/checks/uncovered_ink.py, in two flows:
    --missing-bbox   (the default) text outside every detected box gets a new Text box, in red with its share
                     of the page (whether or not the page counts as flagged): the ink of the missed lines, its sides
                     on the column edges most detected boxes share (uncovered_ink.analyse)
    --correct-bbox   detected boxes are extended with the text that probably belongs to them: lines a box cuts
                     through or that stick out of it, and single missed lines right against a box; the extended
                     boxes are labelled "corrected" (uncovered_ink.correct_boxes)
With both, the boxes are corrected first and only what is still missed gets a red box. Both go through
uncovered_ink.fix_regions, the same function the pipeline's detect_layout applies (there both are on by default).
Under the boxes, a heatmap shows the uncovered ink the missed text is found in (blue = paper texture,
yellow to red = text); turn it off with --no-heatmap.

Output (output/ is gitignored, so the images stay local):
    output/yolo_tests/<name>/<model>/<page>.jpg   one folder per --weights
    output/yolo_tests/<name>/summary.txt          the sampled pages, the models and the region counts and the uncovered ink per page

Usage:
    # The fine-tuned model next to the current one, on 20 random pages:
    uv run python -m src.utils.yolo_training.visualize --pages /path/to/TIF/1880 \\
        --weights runs/finetunenolist28102026/weights/best.pt --weights model/best.pt

    # Extend the detected boxes, and box what is still missed:
    uv run python -m src.utils.yolo_training.visualize --pages /path/to/TIF/1880 --correct-bbox --missing-bbox
"""

import argparse
import random

from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from PIL import Image

from src.checks.uncovered_ink import Config as InkConfig, describe_fixes, fix_regions, is_flagged
from src.processors.record_processor.pipeline import IOManager, RecordManager

RED = (255, 0, 0)  # the saved arrays are RGB


def model_name(weights: Path) -> str:
    """ The run name for runs/<name>/weights/best.pt, otherwise the file's stem (e.g. 'best' for model/best.pt). """

    return weights.parent.parent.name if weights.parent.name == "weights" else weights.stem


def ink_heatmap(page: np.ndarray, ink: dict, saturation: float = 0.6) -> np.ndarray:
    """ PAGE (RGB array) with the uncovered ink heat from analyse (INK, see uncovered_ink.ink_heat) blended in.
        Shares of SATURATION and up are the hottest colour. At 0.6 the threshold for missed text (heat_min 0.3) is
        the middle of the scale: yellow to red counts as text, blue is paper texture.
    """

    heat = np.clip(ink["heat"] / saturation, 0, 1)
    heat = cv2.resize(heat, (page.shape[1], page.shape[0]), interpolation=cv2.INTER_LINEAR)

    color = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = (np.sqrt(heat) * 0.65)[..., None]  # sqrt: faint ink still shows
    return (page * (1 - alpha) + color * alpha).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", required=True, type=Path, help="Folder of scanned pages to sample from")
    parser.add_argument("--weights", type=Path, action="append", help="YOLO weights to test, repeatable (default: model/best.pt)")
    parser.add_argument("--sample", type=int, default=20, help="Number of random pages to test, 0 = all (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42, help="Seed for picking the pages, the same seed gives the same pages (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=Path("output/yolo_tests"), help="Directory to save the tests in (default: %(default)s)")
    parser.add_argument("--name", default=None, help="Name of this test under --output (default: <pages folder>_<timestamp>)")
    parser.add_argument("--no-heatmap", action="store_true", help="Don't draw the uncovered-ink heatmap under the boxes")
    parser.add_argument("--missing-bbox", action="store_true", help="Draw a new box around text outside every detected box (default when neither flow is given)")
    parser.add_argument("--correct-bbox", action="store_true", help="Extend detected boxes with the text around them that belongs to them")
    args = parser.parse_args()
    if not args.correct_bbox:
        args.missing_bbox = True

    weights = args.weights or [Path("model/large_finetune/best.pt")]
    for path in weights:
        if not path.exists():
            raise SystemExit(f"YOLO weights not found: {path}")
    names = [model_name(path) for path in weights]
    if len(set(names)) != len(names):
        raise SystemExit(f"--weights must have different run names to get their own folder: {names}")

    page_paths = IOManager.collect_image_files(args.pages)
    if not page_paths:
        raise SystemExit(f"No page images found under {args.pages}")
    if args.sample and args.sample < len(page_paths):
        page_paths = sorted(random.Random(args.seed).sample(page_paths, args.sample))

    test_dir = args.output / (args.name or f"{args.pages.name}_{datetime.now():%Y%m%d_%H%M%S}")
    if test_dir.exists():
        raise SystemExit(f"{test_dir} already exists, pick a new --name")

    # Imported here so --help and argument errors don't wait for torch
    from ultralytics.utils.plotting import Annotator, colors

    from src.processors.record_processor.data import ConfigParameter
    from src.processors.record_processor.pipeline.vision_analyzer import VisionAnalyzer

    # Layout fixes off in detect_layout, they are applied below with the flows of the flags (and their heat kept for drawing)
    config = ConfigParameter(50, 0.85, 0.4, 200, 300, True, set(), set(), correct_bbox=False, missing_bbox=False)
    flows = [flag for flag, on in (("--correct-bbox", args.correct_bbox), ("--missing-bbox", args.missing_bbox)) if on]
    summary = [f"Pages: {args.pages} ({len(page_paths)} sampled, seed {args.seed}), flows: {' '.join(flows)}",
               f"Thresholds: {config.yolo_confidence}, per label {config.yolo_label_confidence}", ""]

    for name, path in zip(names, weights):
        analyzer = VisionAnalyzer(config, str(path), None)
        class_index = {label: index for index, label in analyzer.yolo_model.names.items()}
        (test_dir / name).mkdir(parents=True)
        totals = Counter()
        flags = 0
        corrections = 0
        summary.append(f"{name} ({path})")

        for number, page_path in enumerate(page_paths, start=1):
            image = RecordManager.open_page(page_path)
            if image is None:
                continue
            regions = analyzer.detect_layout(image)

            # Ink outside every detected box: optionally the boxes extended with it first, then a heatmap under the
            # boxes and the areas that still count as missed in red on top
            page = np.array(image)
            ink_config = InkConfig()
            regions, ink = fix_regions(cv2.cvtColor(page, cv2.COLOR_RGB2BGR), regions, ink_config, args.correct_bbox, args.missing_bbox)
            corrected = sum(1 for region in regions if region.get("corrected"))
            corrections += corrected
            if not args.no_heatmap:
                page = ink_heatmap(page, ink)

            # Drawn with OpenCV on an array, the PIL drawing sizes its labels to the image and covers half the page.
            # Missed text gets a new Text region, in red; corrected boxes keep their own label
            annotator = Annotator(page, line_width=3, pil=False)
            for region in regions:
                if region.get("missed"):
                    label, color = f"Text missed {region['ink'] * 100:.2f}% ~{region['lines']} lines", RED
                else:
                    label = f"{region['label']} {region['confidence']:.2f}" + (" corrected" if region.get("corrected") else "")
                    color = colors(class_index[region["label"]])
                annotator.box_label(region["bbox"], label, color=color)
            drawn = annotator.result()
            flagged = is_flagged(ink["total"], ink["top"], ink_config)
            Image.fromarray(drawn).save(test_dir / name / f"{page_path.stem}.jpg", quality=85)

            counts = Counter(region["label"] for region in regions if not region.get("missed"))
            totals += counts
            line = f"{page_path.name}: " + ", ".join(f"{label} {count}" for label, count in counts.most_common())
            line += f" | corrected {corrected} boxes" if args.correct_bbox else ""
            line += f" | uncovered ink {ink['total'] * 100:.2f}% in {len(ink['comps'])} areas" + (" FLAGGED" if flagged else "")
            flags += flagged
            summary.append(f"  {line}")
            print(f"[{name} {number}/{len(page_paths)}] {line}")
            for fix in describe_fixes(regions):
                summary.append(f"    {fix}")
                print(f"    {fix}")

        summary += ["  TOTAL: " + ", ".join(f"{label} {count}" for label, count in totals.most_common()),
                    *([f"  CORRECTED boxes: {corrections}"] if args.correct_bbox else []),
                    f"  FLAGGED for missed text: {flags}/{len(page_paths)}", ""]

    (test_dir / "summary.txt").write_text("\n".join(summary))
    print(f"Saved to {test_dir}")


if __name__ == "__main__":
    main()
