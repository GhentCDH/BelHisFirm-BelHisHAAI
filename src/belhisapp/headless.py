""" BelHisHAAI without the dashboard: the same pipeline run, configured with flags only, its log on stdout.

    belhishaai --headless --pages input/staatsblad_1923 --output output/run_042
    belhishaai --headless --output output/run_042 --stages tables ocr --table-steps parse excel

Every dashboard field has a flag, see HEADLESS.md. Like the dashboard it checks the paths, warns when vLLM is not
reachable for STRUCTURING, runs the selected stages in one pipeline process (so the models are loaded once), shows
when every stage starts and ends, and ends with the timeline and a summary of every error.

Exit code: 0 when the run completed without errors, 1 when it failed (or the flags are wrong), 2 when it completed
but errors were logged, 130 when it was interrupted with Ctrl+C.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from src.belhisapp.glm_checkpoint import DEFAULT_MODEL_ID, resolve_checkpoint
from src.belhisapp.pipeline_runner import (
    DEFAULT_CONCURRENCY,
    DEFAULT_GLM_URL,
    DEFAULT_OUTPUT,
    DEFAULT_OUTPUT_NEEDS_RECORDS,
    DEFAULT_VLLM_MODEL,
    DEFAULT_VLLM_URL,
    DEFAULT_YOLO_WEIGHTS,
    ERROR_CONTINUATION,
    PIPELINE_STAGES,
    REPO_ROOT,
    STAGE_LABELS,
    TABLE_STEPS,
    DEFAULT_TABLE_STEPS,
    build_pipeline_command,
    check_vllm_reachable,
    ensure_glm_server,
    needs_glm,
    stop_glm_server,
    run_folder,
    classify_line,
    describe_exit,
    format_duration,
    parse_stage_marker,
    stage_color,
    stage_of,
)

EXIT_OK, EXIT_FAILED, EXIT_ERRORS, EXIT_INTERRUPTED = 0, 1, 2, 130


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="belhishaai",
        description="BelHisHAAI: without flags the dashboard, with --headless the same pipeline run from flags only.",
        epilog="All flags are described in HEADLESS.md.",
    )
    parser.add_argument("--headless", action="store_true", help="Run without the dashboard, configured by the flags below")

    paths = parser.add_argument_group("paths")
    paths.add_argument("--pages", type=Path, help="Folder of scanned pages (PAGES, required for the records stage)")
    paths.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                       help="Output folder shared by all stages (OUTPUT, default: a new output/pipeline-test/<datetime> in the repo)")
    paths.add_argument("--skip-pages", type=int, default=0,
                       help="Records stage: start after this many pages of --pages, in sorted order (default: 0)")
    paths.add_argument("--sample", type=int, default=0,
                       help="Records stage: only process this many consecutive pages from there on (default: 0 = all)")

    stages = parser.add_argument_group("stages")
    stages.add_argument("--stages", nargs="+", choices=PIPELINE_STAGES, default=PIPELINE_STAGES,
                        help="Stages to run, always in pipeline order (default: all three)")
    stages.add_argument("--table-steps", nargs="+", choices=TABLE_STEPS, default=DEFAULT_TABLE_STEPS,
                        help="Sub-stages of the tables stage, always in pipeline order (default: all but parse, the post-processing "
                             "of addresses, gender and counts in words, which runs only when asked)")
    stages.add_argument("--text-output", action="store_true",
                        help="Instead of the stages: per page only the layout and the OCR of its text boxes, every "
                             "paragraph (layout region) in its own file, then stop. No records, tables or exports")
    stages.add_argument("--tables-only", action="store_true",
                        help="Instead of the stages: per page only the layout and its tables (with the caption above them), "
                             "through the sub-stages of --table-steps. No record splitting, body OCR or PDF/CSV")

    advanced = parser.add_argument_group("advanced")
    advanced.add_argument("--weights", type=Path, default=DEFAULT_YOLO_WEIGHTS, help="YOLO layout model weights (default: model/best.pt)")
    advanced.add_argument("--vllm-model", default=DEFAULT_VLLM_MODEL, help="Model served by vLLM for STRUCTURING (default: %(default)s)")
    advanced.add_argument("--vllm-url", default=DEFAULT_VLLM_URL, help="vLLM OpenAI-compatible base URL (default: %(default)s)")
    advanced.add_argument("--test-connection", action="store_true", help="Only check whether vLLM is reachable at --vllm-url, then exit")
    advanced.add_argument("--glm-checkpoint", default=None,
                          help=f"GLM-OCR checkpoint: a merged checkpoint folder or a Hugging Face id (default: {DEFAULT_MODEL_ID})")
    advanced.add_argument("--glm-url", default=DEFAULT_GLM_URL,
                          help="GLM-OCR server (src/utils/start_glm_ocr_vllm.sh); when it can't be reached GLM-OCR runs "
                               "in-process instead, several times slower (default: %(default)s)")
    advanced.add_argument("--glm-local", action="store_true",
                          help="Run GLM-OCR in-process (with --glm-checkpoint) instead of on its server")
    advanced.add_argument("--keep-glm-server", action="store_true",
                          help="Leave the GLM-OCR server running after the run when belhishaai started it (default: stop it)")
    advanced.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Structuring calls in flight at once (default: %(default)s)")
    advanced.add_argument("--focus-shareholders", action="store_true", help="Only keep an image copy next to the JSON of shareholder registers")
    advanced.add_argument("--correct-bbox", action=argparse.BooleanOptionalAction, default=True,
                          help="Extend layout boxes with the text around them that belongs to them (default: on)")
    advanced.add_argument("--missing-bbox", action=argparse.BooleanOptionalAction, default=True,
                          help="Add a Text box for text outside every layout box (default: on)")
    advanced.add_argument("--output-layout", action="store_true",
                          help="Save the layout of every page drawn on it to a layout/ folder in its record, to check it")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """ The flags, refusing run options without --headless (the dashboard would silently ignore them).
        --test-connection is headless by itself. """

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.test_connection:  # only a check, never the dashboard
        args.headless = True
    if not args.headless:
        given = sorted(f"--{name.replace('_', '-')}" for name, value in vars(args).items()
                       if name != "headless" and value != parser.get_default(name))
        if given:
            parser.error(f"{', '.join(given)} only apply with --headless (without it the dashboard opens)")
    return args


# Colors only on a terminal, and not with NO_COLOR set (https://no-color.org)
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
LEVEL_COLORS = {"error": "#E88A8A", "fail": "#E88A8A", "warn": "#E0A96D"}


def paint(text: str, color: str | None, bold: bool = False) -> str:
    if not (COLOR and color):
        return text
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"\033[{'1;' if bold else ''}38;2;{r};{g};{b}m{text}\033[0m"


def say(text: str = "", color: str | None = None, bold: bool = False) -> None:
    print(paint(text, color, bold), flush=True)


def say_line(line: str) -> None:
    """ A line of the pipeline: red/orange for errors and warnings, else the tint of its stage. """
    level = classify_line(line)
    if level in LEVEL_COLORS:
        say(line, LEVEL_COLORS[level], bold=level != "warn")
    else:
        say(line, stage_color(stage_of(line)))


def validate(args: argparse.Namespace) -> str | None:
    """ What is wrong with the flags for a run, the same checks as the dashboard's RUN PIPELINE. None when fine. """

    if args.text_output and args.tables_only:
        return "--text-output and --tables-only are two separate runs, pick one."
    if args.text_output or args.tables_only:
        flag = "--text-output" if args.text_output else "--tables-only"
        if args.stages != PIPELINE_STAGES or (args.text_output and args.table_steps != DEFAULT_TABLE_STEPS):
            return f"{flag} runs instead of the stages, leave out --stages" + (" and --table-steps." if args.text_output else ".")
        if args.pages is None:
            return f"--pages is required for {flag}."
        if not args.pages.exists():
            return f"--pages folder not found: {args.pages}"
    elif args.output == DEFAULT_OUTPUT and "records" not in args.stages:
        return DEFAULT_OUTPUT_NEEDS_RECORDS
    if "records" in args.stages and args.pages is None:
        return "--pages is required when the records stage runs."
    if "records" in args.stages and not args.pages.exists():
        return f"--pages folder not found: {args.pages}"
    if (args.skip_pages or args.sample) and "records" not in args.stages and not (args.text_output or args.tables_only):
        return "--skip-pages and --sample only apply to the records stage, --text-output and --tables-only."
    if args.skip_pages < 0 or args.sample < 0:
        return "--skip-pages and --sample can't be negative."
    if args.concurrency <= 0:
        return f"--concurrency must be a positive number: {args.concurrency}"
    return None


def run_headless(args: argparse.Namespace) -> int:
    if args.test_connection:
        ok, detail = check_vllm_reachable(args.vllm_url)
        say(f"[ OK ]  vLLM reachable at {args.vllm_url} ({detail})" if ok else f"[ FAIL ] vLLM not reachable at {args.vllm_url}: {detail}")
        return EXIT_OK if ok else EXIT_FAILED

    problem = validate(args)
    if problem:
        say(f"[ FAIL ] {problem}")
        return EXIT_FAILED
    try:
        checkpoint = resolve_checkpoint(args.glm_checkpoint)
    except ValueError as e:
        say(f"[ FAIL ] {e}")
        return EXIT_FAILED

    if args.text_output:  # its own short run instead of the stages
        stages, steps = ["text"], []
    elif args.tables_only:  # the table sub-stages on the pages, instead of the stages
        stages, steps = ["tables-only"], [step for step in TABLE_STEPS if step in args.table_steps]
    else:
        stages = [stage for stage in PIPELINE_STAGES if stage in args.stages]
        steps = [step for step in TABLE_STEPS if step in args.table_steps]
    selected = stages + ([f"tables.{step}" for step in steps] if "tables" in stages or "tables-only" in stages else [])
    say("=== PIPELINE START (headless) ===")
    for key in STAGE_LABELS:
        say(f"  {STAGE_LABELS[key]:<28} {'PENDING' if key in selected else 'SKIPPED'}")
    say(f"  layout fixes: correct-bbox {'on' if args.correct_bbox else 'off'}, missing-bbox {'on' if args.missing_bbox else 'off'}"
        f", layout images {'on' if args.output_layout else 'off'}")

    if "tables.structure" in selected:
        ok, detail = check_vllm_reachable(args.vllm_url)
        say(f"[ OK ]  vLLM reachable at {args.vllm_url} ({detail})" if ok
            else f"[ WARN ]  vLLM may be unreachable at {args.vllm_url}: {detail} - attempting anyway")

    # The pipeline process runs in the repo: paths given relative to here, the default output a new folder per run
    # in the repo
    output = run_folder() if args.output == DEFAULT_OUTPUT else args.output.resolve()
    say(f"  output: {output}" + (f", pages {args.skip_pages + 1} to {args.skip_pages + args.sample}" if args.sample else
                                 f", from page {args.skip_pages + 1}" if args.skip_pages else ""))
    command = build_pipeline_command(stages, output, args.pages.resolve() if args.pages else None, args.weights.resolve(),
                                     args.vllm_url, args.vllm_model, steps,
                                     checkpoint, args.concurrency,
                                     args.focus_shareholders, args.correct_bbox, args.missing_bbox, args.output_layout,
                                     args.skip_pages, args.sample, None if args.glm_local else args.glm_url)
    say(f"$ {' '.join(command)}")

    # The GLM-OCR server: started here when it is local and not running yet, and stopped again afterwards
    glm_url = None if args.glm_local else args.glm_url
    started = ensure_glm_server(glm_url, say, checkpoint) if needs_glm(stages, steps) else False
    try:
        return HeadlessRun(selected).execute(command)
    finally:
        if started and not args.keep_glm_server:
            stop_glm_server(say)


class HeadlessRun:
    """ One pipeline process: its output passed through, the stage markers turned into start/done lines with their
        duration, and every error collected for the summary at the end (like the dashboard's error tracking). """

    def __init__(self, selected: list[str]):
        self.selected = selected
        self.started: dict[str, float] = {}
        self.elapsed: dict[str, float] = {}
        self.active: list[str] = []
        self.errors: list[tuple[str, list[str]]] = []  # (where it happened, lines of the error)
        self.in_error = False

    def begin(self, key: str) -> None:
        if key in self.active:
            return
        self.started[key] = time.monotonic()
        self.active.append(key)
        say(f"\n>>> {STAGE_LABELS[key].strip()}  RUNNING", stage_color(key), bold=True)

    def finish(self, key: str) -> None:
        if key not in self.active:
            return
        self.active.remove(key)
        self.elapsed[key] = time.monotonic() - self.started[key]
        errors = sum(1 for where, _ in self.errors if STAGE_LABELS[key].strip() in where)
        status = f"⚠ {errors} ERR  DONE" if errors else "DONE"
        say(f">>> {STAGE_LABELS[key].strip()}  {status} {format_duration(self.elapsed[key])}", stage_color(key), bold=True)

    def track_error(self, line: str, is_error: bool) -> None:
        if not is_error:
            self.in_error = False
            return
        if self.in_error and line.startswith(ERROR_CONTINUATION):
            self.errors[-1][1].append(line)
            return
        self.in_error = True
        self.errors.append((" / ".join(STAGE_LABELS[key].strip() for key in self.active) or "PIPELINE", [line]))

    def execute(self, command: list[str]) -> int:
        pipeline_start = time.monotonic()
        # The first stage counts as running from here on, which puts the model loading on its clock
        self.begin(self.selected[0])
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}  # stdout is a pipe, Python would block-buffer it
        process = subprocess.Popen(command, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        try:
            for line in process.stdout:
                line = line.rstrip("\n")
                marker = parse_stage_marker(line)
                if marker is not None and marker[0] in self.selected:
                    if marker[1] == "start":
                        self.begin(marker[0])
                    else:
                        self.finish(marker[0])
                    continue
                self.track_error(line, classify_line(line) == "error")
                say_line(line)
            returncode = process.wait()
        except KeyboardInterrupt:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
            say("\n=== PIPELINE ABORTED ===")
            for key in self.active:
                say(f">>> {STAGE_LABELS[key].strip()}  ABORTED")
            return EXIT_INTERRUPTED

        failed = returncode != 0
        if failed:
            reason = describe_exit(returncode)
            self.track_error(reason, True)
            say(f"[ FAIL ] {reason}")
            for key in self.active:
                say(f">>> {STAGE_LABELS[key].strip()}  FAILED")
        else:
            say("\n=== TIMELINE ===")
            for key in self.selected:
                if key in self.elapsed:
                    indent = "    " if "." in key else ""
                    say(f"{indent}{STAGE_LABELS[key]:<{28 - len(indent)}} {format_duration(self.elapsed[key]):>10}")
            say(f"{'TOTAL':<28} {format_duration(time.monotonic() - pipeline_start):>10}")

        if self.errors:
            count = len(self.errors)
            say(f"\n=== ⚠ {count} ERROR{'S' if count != 1 else ''} ===")
            for number, (where, lines) in enumerate(self.errors, start=1):
                say(f"\n--- error {number}/{count} during {where} ---")
                for error_line in lines:
                    say(error_line)
            outcome = "Pipeline FAILED" if failed else "Pipeline finished, but not everything went well"
            say(f"\n{outcome}: {count} error{'s' if count != 1 else ''}, listed above.")
            return EXIT_FAILED if failed else EXIT_ERRORS

        say("\nPipeline complete.")
        return EXIT_OK
