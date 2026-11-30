"""Transcribe images with GLM-OCR only: no layout detection, no records, every image read as a whole.

Uses the pipeline's own GLM-OCR engine (src/processors/record_processor/utils/glm_ocr_engine.py) with the fine-tuned
checkpoint at model/glm-ocr when it is there (else the base zai-org/GLM-OCR), and by default the prompt the pipeline
reads text blocks with. Runs on the GPU. For the text of every layout region in its own file, use the pipeline
(belhishaai --headless ... --text-output, see HEADLESS.md).

Input: image files and/or folders of images (.jpg .jpeg .png .tif .tiff .jp2), in file-name order.
Output: one <image name>.txt per image in --output (default: a new output/glm-ocr/<datetime> in the repo), plus
all.txt with every transcription under a header with its file name. With a single image the text is also printed.

Usage:
    # One page
    uv run python -m src.utils.glm_ocr_transcribe /path/to/page_0477.tif

    # 20 pages of a folder from page 101 on, with another checkpoint
    uv run python -m src.utils.glm_ocr_transcribe /path/to/TIF/1912/III --skip-pages 100 --sample 20 \\
        --checkpoint model/glm-ocr-v2

    # A crop, with a prompt of your own
    uv run python -m src.utils.glm_ocr_transcribe crop.png --prompt "Transcribe the table in this image."

    # The original model and settings, to compare with the fine-tuned one
    uv run python -m src.utils.glm_ocr_transcribe /path/to/page_0477.tif --original
"""

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO_ROOT / "model" / "glm-ocr"
DEFAULT_OUTPUT = REPO_ROOT / "output" / "glm-ocr"
# The pipeline's prompt for a text block (OCRProcessor.BLOCK_OCR_PROMPT)
DEFAULT_PROMPT = "Transcribe all text in this image exactly as printed, preserving line breaks."
# --original: the base model with the prompt its model card gives for text (https://huggingface.co/zai-org/GLM-OCR,
# "Text Recognition:", next to "Table Recognition:" and "Formula Recognition:"). Its decoding is the base model's
# generation_config (greedy), which the engine uses anyway
ORIGINAL_MODEL = "zai-org/GLM-OCR"
ORIGINAL_PROMPT = "Text Recognition:"
# The pipeline reads single blocks with 2048, which cuts a full two-column page off before its end; 8192 reads the
# whole page and costs nothing extra on a shorter one (generation stops at the end of the text)
DEFAULT_MAX_NEW_TOKENS = 8192
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".jp2"}

logger = logging.getLogger(__name__)


def collect_images(inputs: list[Path]) -> list[Path]:
    """ The image files among INPUTS, and those inside the folders among them, each folder in file-name order. """

    images = []
    for path in inputs:
        if path.is_dir():
            images += sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        elif path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)
        else:
            raise SystemExit(f"Not an image or a folder: {path}")
    return images


def open_image(path: Path) -> Image.Image:
    """ PATH as RGB, the first page of a multi-page TIFF. """

    image = Image.open(path)
    if getattr(image, "n_frames", 1) > 1:
        logger.warning(f"{path.name} has {image.n_frames} pages, transcribing the first")
        image.seek(0)
    return image.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help="Image files and/or folders of images")
    parser.add_argument("--output", type=Path, default=None,
                        help="Folder to write the transcriptions to (default: a new output/glm-ocr/<datetime> in the repo)")
    parser.add_argument("--original", action="store_true",
                        help=f"The original model and settings: {ORIGINAL_MODEL} (not model/glm-ocr) with its model card's "
                             f"prompt \"{ORIGINAL_PROMPT}\", output in a <datetime>_original folder")
    parser.add_argument("--checkpoint", default=None,
                        help="GLM-OCR checkpoint folder or Hugging Face id (default: model/glm-ocr if present, else zai-org/GLM-OCR)")
    parser.add_argument("--prompt", default=None, help="Prompt sent with every image (default: the pipeline's text-block prompt)")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                        help="Most tokens to generate per image, a transcription ending mid-sentence ran out of them (default: %(default)s)")
    parser.add_argument("--skip-pages", type=int, default=0, help="Start after this many images, in file-name order (default: 0)")
    parser.add_argument("--sample", type=int, default=0, help="Only transcribe this many images from there on (default: 0 = all)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3"):  # one line per Hugging Face request otherwise
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.original and (args.checkpoint or args.prompt):
        parser.error("--original sets the model and the prompt, leave out --checkpoint and --prompt")
    if args.skip_pages < 0 or args.sample < 0:
        parser.error("--skip-pages and --sample can't be negative")
    for path in args.inputs:
        if not path.exists():
            parser.error(f"Not found: {path}")

    found = collect_images(args.inputs)
    images = found[args.skip_pages:args.skip_pages + args.sample if args.sample else None]
    if not images:
        raise SystemExit(f"No images to transcribe ({len(found)} found, --skip-pages {args.skip_pages})")
    if len(images) < len(found):
        logger.info(f"Transcribing {len(images)} of {len(found)} image(s): {images[0].name} to {images[-1].name}")

    if args.original:
        args.checkpoint, args.prompt = ORIGINAL_MODEL, ORIGINAL_PROMPT
    if args.checkpoint is None:
        args.checkpoint = str(DEFAULT_CHECKPOINT) if DEFAULT_CHECKPOINT.exists() else None
    args.prompt = args.prompt or DEFAULT_PROMPT
    output = args.output or DEFAULT_OUTPUT / f"{datetime.now():%Y%m%d_%H%M%S}{'_original' if args.original else ''}"
    output.mkdir(parents=True, exist_ok=True)

    # Imported here so --help and argument errors don't wait for torch
    from src.processors.record_processor.utils.glm_ocr_engine import MODEL_ID, GLMOCREngine

    engine = GLMOCREngine(args.checkpoint) if args.checkpoint else GLMOCREngine()
    logger.info(f"GLM-OCR: {args.checkpoint or MODEL_ID}, prompt \"{args.prompt}\", at most {args.max_new_tokens} "
                f"tokens per image, writing to {output}")

    combined = []
    for number, path in enumerate(images, start=1):
        start = time.monotonic()
        text = engine.ocr(open_image(path), prompt=args.prompt, max_new_tokens=args.max_new_tokens)
        (output / f"{path.stem}.txt").write_text(text + "\n", encoding="utf-8")
        combined.append(f"===== {path.name} =====\n{text}\n")
        logger.info(f"[{number}/{len(images)}] {path.name}: {len(text.splitlines())} line(s), {len(text)} characters, "
                    f"{time.monotonic() - start:.1f}s")

    (output / "all.txt").write_text("\n".join(combined), encoding="utf-8")
    if len(images) == 1:
        print(f"\n{text}\n")
    logger.info(f"Saved to {output}")


if __name__ == "__main__":
    main()
