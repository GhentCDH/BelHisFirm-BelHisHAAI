"""Build the GLM-OCR fine-tune dataset from the table annotator's corrections (Label Studio table grid project,
LS_GRID_PROJECT_ID / --project) plus the plain-text pairs the current checkpoint was trained on.

The corrected tables are made into well-formed grids without changing their content: a row with fewer cells than
the widest row of its table gets empty cells at its end (the annotators leave trailing empty cells out, the values
they typed are in their columns already), rows without any text are dropped, and the table is written compactly in
the format of table_grid.rows_to_html (the "Table Recognition:" target). Every table is checked afterwards: the
text of its cells, in order, must be the text of the annotation, else the build stops.

The train/held-out split follows the plain-text dataset (--text-dataset, "OCR data 189" by default): a table whose
crop is held out there is held out here, so no checkpoint was ever trained on the held-out crops and the numbers of
evaluate.py stay comparable with the earlier runs. A table not in that dataset is held out with --held-out-fraction.

Output (--out):
    table/train/<stem>.png + <stem>.html     corrected table crops, target for "Table Recognition:"
    table/held_out/...
    text/train/<stem>.png + <stem>.txt       the plain-text pairs (copied from --text-dataset)
    text/held_out/...
    fixes.json                               per table: what was made well-formed

Usage:
    uv run python -m src.utils.glm_training.build_table_dataset
    uv run python -m src.utils.glm_training.build_table_dataset --project 122 --out datasets/glm_ocr_tables
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import shutil
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.utils.labelstudio_preannotate.preannotate_table_grid import _annotation_text
from src.utils.labelstudio_preannotate.refresh_table_preview import html_problems
from src.utils.labelstudio_preannotate.table_grid import grid_rows, rows_to_html

DEFAULT_TEXT_DATASET = Path("../BelHisFirm---HisTableFinder/src/belhisfirm_histablefinder/datasets/OCR data 189")
DEFAULT_OUT = Path("datasets/glm_ocr_tables")
SPLITS = ("train", "held_out")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def core_name(name: str) -> str:
    """ The crop's name without Label Studio's upload hash prefixes ("cb2fbadc-d837845d-EHC_..." -> "EHC_..."). """

    return re.sub(r"^(?:[0-9a-f]{8}-)+", "", Path(name).stem)


def _text(s: str) -> str:
    return re.sub(r"\s", "", s)


def fix_table(annotation: str) -> tuple[str, dict]:
    """ (the annotation ANNOTATION as a well-formed table, what was changed). Only empty cells are added and empty
        rows dropped: raises ValueError when the cell text would change. """

    rows = grid_rows(annotation.replace("\n", ""))
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    fixed = rows_to_html(padded)

    # Content check: the cell texts of the annotation, in order, are the cell texts of the fixed table
    original = _text(html.unescape(re.sub(r"<[^>]+>", "", annotation))).replace("》", "»").replace("《", "«")
    if _text("".join(cell for row in padded for cell in row)) != original:
        raise ValueError("cell text changed")
    if html_problems(fixed):
        raise ValueError(f"still not well-formed: {html_problems(fixed)}")
    return fixed, {
        "rows": len(rows), "columns": width,
        "padded_rows": sum(len(row) < width for row in rows),
        "empty_cells_added": sum(width - len(row) for row in rows),
        "problems_before": html_problems(annotation),
    }


def text_split(text_dataset: Path) -> dict[str, str]:
    """ {core name: "train" | "held_out"} of every pair in TEXT_DATASET. """

    return {core_name(p.name): split for split in SPLITS for p in (text_dataset / split).glob("*.txt")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=int, help="The table grid project (default: LS_GRID_PROJECT_ID, else 122)")
    parser.add_argument("--text-dataset", type=Path, default=DEFAULT_TEXT_DATASET,
                        help="Plain-text dataset with train/ and held_out/ (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="(default: %(default)s)")
    parser.add_argument("--held-out-fraction", type=float, default=0.15,
                        help="Share of tables not in --text-dataset to hold out (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    load_dotenv(Path(".env"))
    url = (os.environ.get("LS_URL") or "http://localhost:8080").rstrip("/")
    token = os.environ.get("LS_TOKEN") or ""
    project = args.project or int(os.environ.get("LS_GRID_PROJECT_ID") or 122)
    if not token:
        raise SystemExit("Set LS_TOKEN in .env")
    if not (args.text_dataset / "train").is_dir():
        raise SystemExit(f"{args.text_dataset}/train not found (--text-dataset)")
    session = requests.Session()
    session.headers["Authorization"] = f"Token {token}"

    resp = session.get(f"{url}/api/projects/{project}/export", params={"exportType": "JSON", "download_all_tasks": "true"},
                       timeout=300)
    resp.raise_for_status()
    tasks = sorted(resp.json(), key=lambda t: t["id"])

    split_of = text_split(args.text_dataset)
    rng = random.Random(args.seed)
    for split in SPLITS:
        for kind in ("table", "text"):
            (args.out / kind / split).mkdir(parents=True, exist_ok=True)

    fixes, counts = {}, {split: 0 for split in SPLITS}
    for task in tasks:
        annotation = _annotation_text(task)
        if not annotation:
            continue
        name = task["data"].get("file") or str(task["id"])
        stem = core_name(name)
        try:
            table, fix = fix_table(annotation)
        except ValueError as e:
            raise SystemExit(f"task {task['id']} ({name}): {e}")
        split = split_of.get(stem) or ("held_out" if rng.random() < args.held_out_fraction else "train")
        counts[split] += 1
        fixes[stem] = {"task": task["id"], "split": split, **fix}

        image_path = args.out / "table" / split / f"{stem}.png"
        if not image_path.exists():
            image = session.get(f"{url}{task['data']['captioning']}", timeout=120)
            image.raise_for_status()
            image_path.write_bytes(image.content)
        image_path.with_suffix(".html").write_text(table, encoding="utf-8")

    # The plain-text pairs, so the fine-tune keeps the plain transcription the pipeline uses
    text_counts = {}
    for split in SPLITS:
        n = 0
        for txt in sorted((args.text_dataset / split).glob("*.txt")):
            image = next((txt.with_suffix(ext) for ext in IMAGE_EXTENSIONS if txt.with_suffix(ext).exists()), None)
            if image is None:
                continue
            for src in (image, txt):
                dst = args.out / "text" / split / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
            n += 1
        text_counts[split] = n

    (args.out / "fixes.json").write_text(json.dumps(fixes, ensure_ascii=False, indent=1), encoding="utf-8")
    padded = [s for s, f in fixes.items() if f["padded_rows"]]
    print(f"{len(fixes)} corrected table(s): {counts['train']} train, {counts['held_out']} held out")
    print(f"{len(padded)} made well-formed ({sum(fixes[s]['empty_cells_added'] for s in padded)} empty cells added at row "
          f"ends, no text changed); details in {args.out / 'fixes.json'}")
    print(f"plain-text pairs: {text_counts['train']} train, {text_counts['held_out']} held out")
    print(f"written to {args.out}/")


if __name__ == "__main__":
    main()
