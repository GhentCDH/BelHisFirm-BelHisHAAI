""" Command-line entry point for the record pipeline, one stage per invocation.

    uv run python -m src.processors.record_processor.cli --stage records --pages input/ --output output/
    uv run python -m src.processors.record_processor.cli --stage tables  --output output/
    uv run python -m src.processors.record_processor.cli --stage ocr     --output output/

    Several stages can share one process, so the models are only loaded once:

    uv run python -m src.processors.record_processor.cli --stage tables ocr --output output/

    The tables stage has sub-stages (crop, transcribe, structure, parse, excel), pick some with --table-steps:

    uv run python -m src.processors.record_processor.cli --stage tables --table-steps parse excel --output output/
"""

import argparse
import logging
import sys
from pathlib import Path

from src.belhisapp.pipeline_runner import DEFAULT_OUTPUT_NEEDS_RECORDS, run_folder
from src.processors.record_processor.data.table_config import DEFAULT_TABLE_STEPS, TABLE_STEPS
from src.processors.record_processor.record_processor import RecordProcessor
from src.processors.record_processor.utils.log_stage import StageFilter, stage as log_stage

PIPELINE_STAGES = ["records", "tables", "ocr"]
# "text" and "tables-only" run on their own instead of the stages: per page the layout and its text boxes, or the
# layout and its tables (see RecordProcessor.run_text and run_tables_only)
SOLO_STAGES = ["text", "tables-only"]
STAGES = PIPELINE_STAGES + ["all"] + SOLO_STAGES
# Used instead of the base GLM-OCR model when it is there, like the YOLO weights it is not part of the repo
DEFAULT_GLM_CHECKPOINT = Path("model/glm-ocr")


def announce_stage(stage: str, event: str) -> None:
    """ Marker line the dashboard follows a multi-stage run with (parsed by belhisapp.pipeline_runner.parse_stage_marker). """
    print(f"[stage:{stage}] {event}", flush=True)


class LevelPrefixFormatter(logging.Formatter):
    """ Puts "[ ERROR ] " / "[ WARN ] " in front of every line of an error or warning, traceback included,
        so the dashboard can tell them apart from normal output (see belhisapp.pipeline_runner.classify_line).
        Lines after the first get an extra "| ", which is how one error is told from the next. """

    PREFIXES = {logging.WARNING: "[ WARN ] ", logging.ERROR: "[ ERROR ] ", logging.CRITICAL: "[ ERROR ] "}

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if getattr(record, "stage", None):  # the stage the line comes from (utils.log_stage), stages overlap
            text = f"[{record.stage}] {text}"
        prefix = self.PREFIXES.get(record.levelno)
        if prefix is None:
            return text
        first, *rest = text.splitlines() or [""]
        return "\n".join([prefix + first] + [f"{prefix}| {line}" for line in rest])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the record pipeline (or one stage of it).")
    parser.add_argument("--stage", required=True, nargs="+", choices=STAGES,
                        help="One or more stages, always run in pipeline order")
    parser.add_argument("--pages", type=Path, help="Folder of scanned pages (required for the records stage)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output folder shared by all stages (default: a new output/pipeline-test/<datetime>)")
    parser.add_argument("--skip-pages", type=int, default=0,
                        help="Records stage: start after this many pages of --pages, in sorted order (default: 0)")
    parser.add_argument("--sample", type=int, default=0,
                        help="Records stage: only process this many consecutive pages from there on (default: 0 = all)")
    parser.add_argument("--weights", type=Path, default=Path("model/best.pt"), help="YOLO layout model weights")
    parser.add_argument("--vllm-url", default="http://localhost:8000/v1", help="vLLM OpenAI-compatible base URL")
    parser.add_argument("--vllm-model", default="qwen3.6-35b-nvfp4", help="Model name served by vLLM")
    parser.add_argument("--table-steps", nargs="+", choices=TABLE_STEPS, default=DEFAULT_TABLE_STEPS,
                        help="Sub-stages of the tables stage to run, always in pipeline order (default: all but parse, the "
                             "post-processing of addresses, gender and counts in words, which runs only when asked)")
    parser.add_argument("--glm-checkpoint", type=Path, default=None,
                        help="Fine-tuned GLM-OCR checkpoint for the header, body and table transcription "
                             f"(default: {DEFAULT_GLM_CHECKPOINT} if present, else the base GLM-OCR model)")
    parser.add_argument("--glm-url", default="http://localhost:8100/v1",
                        help="GLM-OCR server (src/utils/start_glm_ocr_vllm.sh); when it can't be reached GLM-OCR runs "
                             "in-process instead, which is several times slower (default: %(default)s)")
    parser.add_argument("--glm-local", action="store_true",
                        help="Run GLM-OCR in-process (transformers, --glm-checkpoint) instead of on its server")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Structuring calls in flight against the vLLM server at once")
    parser.add_argument("--correct-bbox", action=argparse.BooleanOptionalAction, default=True,
                        help="Extend layout boxes with the text around them that belongs to them (default: on)")
    parser.add_argument("--missing-bbox", action=argparse.BooleanOptionalAction, default=True,
                        help="Add a Text region for text outside every layout box (default: on)")
    parser.add_argument("--sequential", action="store_true",
                        help="Run the stages one after the other, as before: by default the tables of every record are "
                             "transcribed and structured while the next records are split and the OCR stage runs")
    parser.add_argument("--output-layout", action="store_true",
                        help="Save the layout of every page drawn on it (boxes, fixes, missed-text heatmap) to a layout/ folder in its record")
    parser.add_argument("--focus-shareholders", action="store_true",
                        help="Only keep an image copy next to the JSON of tables that are shareholder registers")
    parser.add_argument("--no-grid-read", dest="grid_read", action="store_false",
                        help="Don't read the tables with GLM-OCR's \"Table Recognition:\" as well: the structuring then "
                             "gets the plain transcription only, as before (default: the cells are read and used)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Always in pipeline order, whatever order they were given in
    solo = [stage for stage in SOLO_STAGES if stage in args.stage]
    if solo:
        if len(args.stage) > 1:
            parser.error(f"--stage {solo[0]} runs on its own, not with other stages")
        stages = solo
    else:
        stages = [stage for stage in PIPELINE_STAGES if stage in args.stage or "all" in args.stage]

    reads_pages = "records" in stages or bool(solo)
    if reads_pages:
        if args.pages is None:
            parser.error(f"--pages is required for the {stages[0]} stage")
        if not args.pages.exists():
            parser.error(f"--pages folder not found: {args.pages}")
    elif args.skip_pages or args.sample:
        parser.error("--skip-pages and --sample only apply to the records, text and tables-only stages")
    if args.output is None:
        if not reads_pages:
            parser.error(DEFAULT_OUTPUT_NEEDS_RECORDS)
        args.output = run_folder(Path("output/pipeline-test"))
    if args.skip_pages < 0 or args.sample < 0:
        parser.error("--skip-pages and --sample can't be negative")
    if not args.weights.exists():
        parser.error(f"YOLO weights not found: {args.weights}")
    if args.glm_checkpoint is None and DEFAULT_GLM_CHECKPOINT.exists():
        args.glm_checkpoint = DEFAULT_GLM_CHECKPOINT
    if args.glm_checkpoint is not None and not args.glm_checkpoint.exists():
        parser.error(f"GLM-OCR checkpoint not found: {args.glm_checkpoint}")

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(LevelPrefixFormatter("%(message)s"))
    handler.addFilter(StageFilter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logger = logging.getLogger(__name__)
    # One "HTTP Request" line per model call would bury the progress lines
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    needs_ocr = "ocr" in stages or "text" in stages
    needs_tables = "tables" in stages or "tables-only" in stages

    current = "startup (loading the pipeline)"
    try:
        processor = RecordProcessor(
            skip_ocr=not needs_ocr,
            skip_tables=not needs_tables,
            yolo_model_path=str(args.weights),
            vllm_base_url=args.vllm_url,
            vllm_model=args.vllm_model,
            table_steps=args.table_steps,
            glm_checkpoint=str(args.glm_checkpoint) if args.glm_checkpoint else None,
            structuring_concurrency=args.concurrency,
            focus_shareholders=args.focus_shareholders,
            correct_bbox=args.correct_bbox,
            missing_bbox=args.missing_bbox,
            output_layout=args.output_layout,
            glm_url=None if args.glm_local else args.glm_url,
            grid_read=args.grid_read,
        )

        args.output.mkdir(parents=True, exist_ok=True)

        ran = list(stages)
        if processor.can_overlap_tables(stages) and not args.sequential:
            # Records, tables (and OCR) as one overlapping run: structuring (vLLM) alongside the local GPU work
            current = "the records, tables and ocr stages" if "ocr" in stages else "the records and tables stages"
            processor.run_records_and_tables(args.pages, args.output, "ocr" in stages, skip_pages=args.skip_pages,
                                             sample=args.sample, announce=announce_stage)
            stages = []

        for stage in stages:
            current = f"the {stage} stage"
            announce_stage(stage, "start")
            with log_stage(stage):  # every log line of the stage starts with [<stage>]
                if stage == "records":
                    processor.run_records(args.pages, args.output, skip_pages=args.skip_pages, sample=args.sample)
                elif stage == "text":
                    processor.run_text(args.pages, args.output, skip_pages=args.skip_pages, sample=args.sample)
                elif stage == "tables-only":
                    processor.run_tables_only(args.pages, args.output, skip_pages=args.skip_pages, sample=args.sample,
                                              on_step=lambda step, event: announce_stage(f"tables.{step}", event))
                elif stage == "tables":
                    processor.run_tables(args.output, on_step=lambda step, event: announce_stage(f"tables.{step}", event))
                else:
                    processor.run_ocr(args.output)
            announce_stage(stage, "done")
    except Exception as e:
        logger.critical(f"Pipeline crashed during {current}: {type(e).__name__}: {e}", exc_info=True)
        return 1

    print(f"Stage '{', '.join(ran)}' complete.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
