""" Builds the pipeline subprocess command and checks what the dashboard (and headless mode) need before a run. """

import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YOLO_WEIGHTS = REPO_ROOT / "model" / "best.pt"
CLI_MODULE = "src.processors.record_processor.cli"

# The pipeline stages and the table sub-stages, in the order they run. The same as PIPELINE_STAGES in cli.py and
# TABLE_STEPS in data/table_config.py (tests/test_headless.py checks that), kept here since importing those loads torch
PIPELINE_STAGES = ["records", "tables", "ocr"]
TABLE_STEPS = ["crop", "transcribe", "structure", "parse", "excel"]
DEFAULT_TABLE_STEPS = ["crop", "transcribe", "structure", "excel"]  # "parse" only on purpose, as DEFAULT_TABLE_STEPS in table_config.py
STAGE_LABELS = {
    "records": "1/3  RECORD SPLITTING",
    "tables": "2/3  TABLE PROCESSING",
    "ocr": "3/3  OCR + EXPORT",
    "tables.crop": "2a  TABLE DETECTION",
    "tables.transcribe": "2b  OCR TRANSCRIPTION",
    "tables.structure": "2c  STRUCTURING",
    "tables.parse": "2d  RULE PARSING",
    "tables.excel": "2e  EXCEL EXPORT",
    "text": "TEXT OUTPUT",  # instead of the stages, see --text-output
    "tables-only": "TABLES ONLY",  # instead of the stages, see --tables-only, with the tables.<step> sub-stages
}
DEFAULT_VLLM_URL = "http://localhost:8000/v1"
DEFAULT_VLLM_MODEL = "qwen3.6-35b-nvfp4"
DEFAULT_CONCURRENCY = 8
DEFAULT_GLM_URL = "http://localhost:8100/v1"  # the GLM-OCR server, src/utils/start_glm_ocr_vllm.sh
DEFAULT_OUTPUT = Path("output/pipeline-test")  # relative to the repo, where the pipeline process runs
DEFAULT_OUTPUT_NEEDS_RECORDS = ("Without --output, every run gets a new folder in output/pipeline-test, without records "
                                "to process: give --output of the run to continue, e.g. output/pipeline-test/<datetime>")


def run_folder(base: Path = REPO_ROOT / DEFAULT_OUTPUT) -> Path:
    """ A new folder for one run under BASE, named after when it started: <base>/<YYYYmmdd_HHMMSS>. """
    return Path(base) / f"{datetime.now():%Y%m%d_%H%M%S}"


# Printed by the CLI around each stage (announce_stage in cli.py). Matched here by format
# rather than imported, since importing the CLI would load torch into the dashboard.
STAGE_MARKER = re.compile(r"^\[stage:([\w.-]+)\] (start|done)$")


ERROR_PREFIX = "[ ERROR ]"
ERROR_CONTINUATION = "[ ERROR ] |"  # a further line of the same error (its traceback)
WARNING_PREFIX = "[ WARN ]"


def build_pipeline_command(stages: list[str], output: Path, pages: Path | None, weights: Path, vllm_url: str, vllm_model: str,
                           table_steps: list[str], glm_checkpoint: str | None, concurrency: int,
                           focus_shareholders: bool, correct_bbox: bool = True, missing_bbox: bool = True,
                           output_layout: bool = False, skip_pages: int = 0, sample: int = 0,
                           glm_url: str | None = DEFAULT_GLM_URL) -> list[str]:
    """ One command for all given stages, so they share a process and the models are loaded once. """
    command = [sys.executable, "-m", CLI_MODULE, "--stage", *stages, "--output", str(output),
               "--weights", str(weights), "--vllm-url", vllm_url, "--vllm-model", vllm_model]
    if ("records" in stages or "text" in stages or "tables-only" in stages) and pages is not None:
        command += ["--pages", str(pages)]
        if skip_pages:
            command += ["--skip-pages", str(skip_pages)]
        if sample:
            command += ["--sample", str(sample)]
    if glm_checkpoint is not None:
        command += ["--glm-checkpoint", glm_checkpoint]
    command += ["--glm-url", glm_url] if glm_url else ["--glm-local"]
    if "tables" in stages or "tables-only" in stages:
        command += ["--table-steps", *table_steps, "--concurrency", str(concurrency)]
        if focus_shareholders:
            command.append("--focus-shareholders")
    # Layout fixes, on by default in the CLI
    if not correct_bbox:
        command.append("--no-correct-bbox")
    if not missing_bbox:
        command.append("--no-missing-bbox")
    if output_layout:
        command.append("--output-layout")
    return command


GLM_SERVER_SCRIPT = REPO_ROOT / "src" / "utils" / "start_glm_ocr_vllm.sh"
GLM_SERVER_CONTAINER = "glm-ocr-vllm"
GLM_SERVER_STARTUP_TIMEOUT = 600  # seconds; it is usually ready after about a minute, the first start also downloads the model (2.2 GB)


def glm_server_reachable(url: str) -> bool:
    try:
        return requests.get(url.rstrip("/") + "/models", timeout=3).ok
    except requests.RequestException:
        return False


def is_local_url(url: str) -> bool:
    return urlparse(url).hostname in ("localhost", "127.0.0.1", "0.0.0.0")


def start_glm_server(url: str, say, checkpoint: str | None = None) -> bool:
    """ Starts the GLM-OCR vLLM server (GLM_SERVER_SCRIPT, Docker) on the port of URL, serving CHECKPOINT (a folder
        or Hugging Face id, None = the script's default, the pipeline's Hugging Face model), and waits until it answers.
        SAY(text) reports progress. Returns whether it is up; on failure the pipeline falls back to GLM-OCR
        in-process (GLMOCREngine), so a run never fails on it. """

    port = urlparse(url).port or 8100
    running = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", GLM_SERVER_CONTAINER],
                             capture_output=True, text=True)
    if running.stdout.strip() != "true":
        say(f"Starting the GLM-OCR server on port {port} (Docker, about a minute)...")
        try:
            result = subprocess.run([str(GLM_SERVER_SCRIPT), *([checkpoint] if checkpoint else [])],
                                    env={**os.environ, "GLM_OCR_PORT": str(port)},
                                    capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as e:
            say(f"[ WARN ]  Could not start the GLM-OCR server: {type(e).__name__}: {e} - GLM-OCR runs in-process instead")
            return False
        if result.returncode != 0:
            say(f"[ WARN ]  Could not start the GLM-OCR server: {(result.stderr or result.stdout).strip()[-300:]} "
                f"- GLM-OCR runs in-process instead")
            return False

    deadline = time.monotonic() + GLM_SERVER_STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if glm_server_reachable(url):
            say(f"[ OK ]  GLM-OCR server ready at {url}")
            return True
        state = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", GLM_SERVER_CONTAINER],
                               capture_output=True, text=True).stdout.strip()
        if state != "true":
            logs = subprocess.run(["docker", "logs", "--tail", "5", GLM_SERVER_CONTAINER], capture_output=True, text=True)
            say(f"[ WARN ]  The GLM-OCR server stopped while starting: {(logs.stdout + logs.stderr).strip()[-300:]} "
                f"- GLM-OCR runs in-process instead")
            return False
        time.sleep(3)
    say(f"[ WARN ]  The GLM-OCR server did not answer within {GLM_SERVER_STARTUP_TIMEOUT}s - GLM-OCR runs in-process instead")
    return False


def stop_glm_server(say) -> None:
    subprocess.run(["docker", "stop", GLM_SERVER_CONTAINER], capture_output=True, text=True)
    say("GLM-OCR server stopped.")


def ensure_glm_server(url: str | None, say, checkpoint: str | None = None) -> bool:
    """ Makes sure the GLM-OCR server at URL runs when the pipeline will use it: starts it when it is a local URL
        that doesn't answer yet, serving CHECKPOINT (see start_glm_server; a server that already runs is used as it
        is, whatever it serves). Returns True when it was started here (so the caller stops it again), False when it
        was already running, is remote, or URL is None (GLM-OCR in-process). """

    if not url or glm_server_reachable(url):
        return False
    if not is_local_url(url):
        say(f"[ WARN ]  GLM-OCR server not reachable at {url} - GLM-OCR runs in-process instead")
        return False
    return start_glm_server(url, say, checkpoint)


def needs_glm(stages: list[str], table_steps: list[str]) -> bool:
    """ Whether a run of these stages reads with GLM-OCR: record headers, table transcription, body OCR, text output. """
    return any(stage in ("records", "ocr", "text") for stage in stages) or (
        any(stage in ("tables", "tables-only") for stage in stages) and "transcribe" in table_steps)


# The stage a pipeline log line comes from: the CLI writes it in front ("[tables.structure] ..."), after the error or
# warning prefix (utils/log_stage.py in the record processor)
STAGE_TAG = re.compile(r"^(?:\[ (?:ERROR|WARN) \] (?:\| )?)?\[([a-z]+(?:[.-][a-z]+)?)\] ")

# A soft tint per stage, so overlapping stages stay apart in the log (errors and warnings keep their own colors).
# The first key the stage starts with wins.
STAGE_COLORS = {
    "records": "#8EC5E8",            # light blue: record splitting (YOLO + GLM-OCR headers)
    "tables.structure": "#C9A8E8",   # lavender: structuring (vLLM)
    "tables.parse": "#E8B48E",       # peach: rule parsing and the export
    "tables.excel": "#E8B48E",
    "tables": "#E8D38E",             # sand: table detection and transcription (GLM-OCR)
    "ocr": "#9EE0B0",                # mint: body OCR
    "text": "#8ED9E8",               # turquoise: the runs of their own
}


def stage_of(line: str) -> str | None:
    """ The stage tag of a pipeline log line, None when it has none. """
    match = STAGE_TAG.match(line)
    return match.group(1) if match else None


def stage_color(stage: str | None) -> str | None:
    """ The color (#rrggbb) of STAGE, also for "tables-only" (as "tables"); None for none. """
    if not stage:
        return None
    return next((color for key, color in STAGE_COLORS.items() if stage == key or stage.startswith(key)), None)


def parse_stage_marker(line: str) -> tuple[str, str] | None:
    """ (stage key, "start" | "done") for a stage marker line, None for any other line.
        A sub-stage has a dotted key, e.g. "tables.structure". """
    match = STAGE_MARKER.match(line.strip())
    return (match.group(1), match.group(2)) if match else None


def check_vllm_reachable(base_url: str, timeout: float = 3.0) -> tuple[bool, str]:
    url = base_url.rstrip("/") + "/models"
    try:
        response = requests.get(url, timeout=timeout)
        return response.ok, f"HTTP {response.status_code}"
    except requests.RequestException as e:
        return False, f"{type(e).__name__}: {e}"


def classify_line(line: str) -> str | None:
    """ Picks a log color for one line of stage output. "error" is a line of an error the pipeline
        logged itself (LevelPrefixFormatter in cli.py), "fail" only looks like trouble. """
    if line.startswith(ERROR_PREFIX):
        return "error"
    if line.startswith(WARNING_PREFIX):
        return "warn"
    lowered = line.lower()
    if "traceback" in lowered or "error" in lowered or "failed" in lowered:
        return "fail"
    if "warning" in lowered or "warn" in lowered:
        return "warn"
    if "complete" in lowered or "finished" in lowered:
        return "ok"
    return None


def describe_exit(returncode: int) -> str:
    """ Why the pipeline process ended, for a non-zero exit. A killed process cannot log a reason itself. """
    if returncode >= 0:
        return f"The pipeline process stopped with exit code {returncode} before finishing."

    try:
        name = signal.Signals(-returncode).name
    except ValueError:
        name = f"signal {-returncode}"

    reason = f"The pipeline process was killed by {name} before finishing, so it could not log why."
    if -returncode == signal.SIGKILL:
        reason += (" This is almost always the system running out of memory:"
                   " check with `journalctl -k | grep -i 'out of memory'`.")
    return reason


def format_duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"
