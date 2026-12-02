"""Turn the corrected table transcriptions of the GLM-OCR fine-tune project into grid pre-annotations (cells per
row) in a new Label Studio project, to be checked by hand and then used to fine-tune GLM-OCR on its
"Table Recognition:" prompt (HTML cells) as well.

For every table task of the source project (default: LS_PROJECT_ID, "BelHisFirm - GLM FineTune") with an
annotation:
    1. GLM-OCR reads the task's image with "Table Recognition:" (the grid read: HTML cells, see table_grid.py)
    2. the grid read is merged with the corrected plain text of the annotation: every grid row with the same digits
       and about the same label as a corrected line takes that line's amounts as written ("426,553 30", "»")
    3. a task in the target project shows the image, the table as HTML (one <tr> per line, to correct; text and
       numbers from the corrected transcription, the cell boundaries from the grid read) and the rows to check: grid rows the corrected text doesn't confirm, corrected lines the grid
       misses, and labels that differ from the corrected text

The image is not uploaded again: the new task points at the source project's copy (/data/upload/<source>/...).
The task keeps the source task's id and the file name, so the corrected rows can be paired with the source's
plain text and its train/held-out split later.

Labeling config of the target project (created with --create-project when LS_GRID_PROJECT_ID is not set):

    <View style="display: flex;">
      <View style="flex: 1; margin-right: 20px;"><Image name="image" value="$captioning"/></View>
      <View style="flex: 1;">
        <Header value="HTML table: one tr per printed row, one td per printed column"/>
        <TextArea name="caption" toName="image" rows="20" editable="true" maxSubmissions="1"/>
        <Header value="Check these rows"/>
        <Text name="check" value="$check"/>
      </View>
    </View>

Rules for correcting (also in the project's description): one <tr> per printed row, also for a subtotal printed
on its own line (with an empty label cell); the column headers (ACTIF., PASSIF.) as the first row; numbers exactly
as printed, with their separators and "»"; one <td> per printed column, empty cells kept
(<tr><td>Caisse</td><td>»</td><td>4,105 23</td></tr>).

Setup in .env (see .env.example): LS_URL, LS_TOKEN, LS_PROJECT_ID (the source), LS_GRID_PROJECT_ID (the target,
optional with --create-project). Needs the GLM-OCR server (src/utils/start_glm_ocr_vllm.sh).

Usage:
    # Dry run: reads and merges every table, writes the tasks to output/labelstudio_table_grid/ for inspection
    uv run python -m src.utils.labelstudio_preannotate.preannotate_table_grid

    # Create the target project and import the tasks
    uv run python -m src.utils.labelstudio_preannotate.preannotate_table_grid --create-project --commit
"""

from __future__ import annotations

import argparse
import html
import io
import json
import os
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import requests
from dotenv import load_dotenv
from PIL import Image

from src.utils.labelstudio_preannotate.client import LabelStudioClient
from src.utils.labelstudio_preannotate.convert_ocr import text_to_prediction
from src.utils.labelstudio_preannotate.table_grid import (
    CELL_SEPARATOR, GRID_MAX_NEW_TOKENS, GRID_OCR_PROMPT, LOOKAHEAD, _letters, digits, grid_rows, loop_check, same_label)

_LS_URL_DEFAULT = "http://localhost:8080"
DEFAULT_GLM_URL = "http://localhost:8100/v1"
DEFAULT_OUT = Path("output/labelstudio_table_grid")
PROJECT_TITLE = "BelHisFirm - GLM FineTune - Table grid"
TABLE_MARK = "_table_"

LABEL_CONFIG = """<View style="display: flex;">
  <View style="flex: 1; margin-right: 20px; position: sticky; top: 0; align-self: flex-start; max-height: 100vh; overflow: auto;">
    <Image name="image" value="$captioning"/>
  </View>
  <View style="flex: 1;">
    <Header value="HTML table: one tr per printed row, one td per printed column"/>
    <TextArea name="caption" toName="image" rows="20" editable="true" maxSubmissions="1"/>
    <Header value="Pre-filled table (as rendered, not updated while editing)"/>
    <HyperText name="preview" value="$table_html"/>
    <Header value="Check these rows"/>
    <Text name="check" value="$check"/>
  </View>
</View>"""

PROJECT_DESCRIPTION = (
    "HTML transcriptions of table crops, for fine-tuning GLM-OCR on 'Table Recognition:'. One <tr> per printed row "
    "(also a subtotal on its own line, with an empty label cell); the column headers as the first row; numbers "
    "exactly as printed, with separators and »; one <td> per printed column, empty cells kept "
    "(<tr><td>Caisse</td><td>»</td><td>4,105 23</td></tr>). Pre-filled from GLM-OCR's grid read merged with the corrected text of the "
    "GLM FineTune project; 'Check these rows' lists where the two disagree."
)


def _annotation_text(task: dict) -> str | None:
    """ The corrected text of TASK: its latest annotation that isn't cancelled, else None. """

    annotations = [a for a in task.get("annotations") or [] if not a.get("was_cancelled")]
    for annotation in sorted(annotations, key=lambda a: a.get("updated_at") or a.get("created_at") or "", reverse=True):
        for result in annotation.get("result") or []:
            if result.get("type") == "textarea" and result["value"].get("text"):
                return "\n".join(result["value"]["text"]).strip()
    return None


RULE_LINE = re.compile(r"^\s*-{3,}\s*")


def _corrected_lines(corrected: str) -> list[str]:
    """ The corrected text's lines, without the "---" rule lines (a rule in front of a subtotal is dropped). """

    return [line for line in (RULE_LINE.sub("", line).strip() for line in corrected.splitlines()) if line]


def _join(lines: list[str]) -> str:
    """ A label printed over several lines as one: "administra-" + "teurs" is "administrateurs". """

    text = lines[0]
    for line in lines[1:]:
        text = text[:-1] + line if re.search(r"[a-zà-ÿ]-$", text) and line[:1].islower() else f"{text} {line}"
    return text


def split_like(cells: list[str], line: str) -> list[str]:
    """ LINE (the corrected text of a row) split into as many cells as the grid row CELLS, where the grid's cell
        boundaries fall: the two are aligned character by character (spaces left out), so the text and numbers
        of every cell come from LINE, only the boundaries from the grid. """

    grid, bounds = "", []
    for cell in cells:
        grid += re.sub(r"\s", "", cell)
        bounds.append(len(grid))
    keep = [i for i, c in enumerate(line) if not c.isspace()]
    compact = "".join(line[i] for i in keep)
    opcodes = SequenceMatcher(None, grid, compact, autojunk=False).get_opcodes()

    def mapped(b: int) -> int:
        for tag, i1, i2, j1, j2 in opcodes:
            if i1 <= b <= i2:
                if tag == "equal" or i2 == i1:
                    return j1 + (b - i1)
                return j1 + round((b - i1) * (j2 - j1) / (i2 - i1))
        return len(compact)

    pieces, last, previous = [], 0, 0
    for b in bounds[:-1]:
        cut = max(previous, min(mapped(b), len(compact)))
        previous = cut
        position = keep[cut] if cut < len(keep) else len(line)
        pieces.append(line[last:position].strip())
        last = position
    pieces.append(line[last:].strip())
    return pieces


def auto_cells(line: str) -> list[str]:
    """ LINE split into cells without a grid row to follow: at runs of 2+ spaces, else before the amounts at its
        end; centimes ("55", "»") stay with their number. """

    parts = [p for p in re.split(r"\s{2,}", line.strip()) if p]
    if len(parts) == 1:
        m = re.search(r"^(.*?[^\d\s,.»])\s+((?:\d[\d,.]*(?:\s+(?:\d{2}|»))?\s*)+)$", line.strip())
        if m:
            parts = [m.group(1), *re.findall(r"\d[\d,.]*(?:\s+(?:\d{2}\b|»))?", m.group(2))]
    cells = []
    for part in parts:
        if cells and re.fullmatch(r"\d{2}|»", part) and re.search(r"\d$", cells[-1]):
            cells[-1] += " " + part
        else:
            cells.append(part)
    return cells


def merge_corrected(rows: list[list[str]], corrected: str) -> tuple[list[list[str]], list[str]]:
    """ The rows of the corrected text, split into cells like the grid read's rows. Each grid row is matched to the
        next corrected line (or 2-3 lines joined: a label printed over several lines; up to LOOKAHEAD ahead) with
        the same digits and about the same label. Returns the rows and notes for the person checking: corrected
        lines the grid misses (put in, split by spacing) and grid rows without a corrected line (left out). """

    lines = _corrected_lines(corrected)
    pointer, out, notes = 0, [], []

    def find(row: list[str]) -> tuple[int, int] | None:
        row_digits, row_text = digits("".join(row)), " ".join(row)
        for i in range(pointer, min(pointer + LOOKAHEAD, len(lines))):
            for k in (1, 2, 3):
                if i + k > len(lines):
                    break
                text = _join(lines[i:i + k])
                if digits(text) == row_digits and (row_digits or _letters(text)) and same_label(text, row_text):
                    return i, k
        return None

    for row in rows:
        match = find(row)
        if match is None:
            if digits("".join(row)):
                notes.append(f"grid row not in the corrected text, left out: {CELL_SEPARATOR.join(row)}")
            continue
        i, k = match
        for skipped in lines[pointer:i]:
            notes.append(f"corrected line the grid misses, split by spacing: {skipped}")
            out.append(auto_cells(skipped))
        line = _join(lines[i:i + k])
        out.append(split_like(row, line) if len(row) > 1 else [line])
        pointer = i + k
    for skipped in lines[pointer:]:
        notes.append(f"corrected line the grid misses, split by spacing: {skipped}")
        out.append(auto_cells(skipped))
    return out, notes


def html_table(rows: list[list[str]]) -> str:
    """ ROWS as the HTML GLM-OCR answers "Table Recognition:" with, one <tr> per line to make it easy to correct
        (the line breaks are dropped again for training). """

    return "<table border=\"1\">\n" + "\n".join(
        "<tr>" + "".join(f"<td>{html.escape(cell, quote=False)}</td>" for cell in row) + "</tr>" for row in rows) + "\n</table>"


def preview_html(table: str) -> str:
    """ TABLE styled for the preview next to the text box: white text and cell borders, for Label Studio's dark
        theme. Only the preview is styled, the pre-annotation (the training target) stays plain. """

    table = table.replace('<table border="1">', '<table style="color:#fff; border-collapse:collapse; font-size:13px;">', 1)
    return table.replace("<td>", '<td style="border:1px solid #888; padding:2px 6px; color:#fff;">')


def preannotate(task: dict, corrected: str, grid_raw: str, height: int) -> tuple[str, str, dict]:
    """ (rows as text, the rows to check as text, stats) for one table task. All text comes from the corrected
        transcription; the grid read only decides where the cells split. """

    rows = grid_rows(grid_raw)
    numbered = [row for row in rows if digits("".join(row))]
    problem = ("no table in the grid read" if not rows else
               "the grid read has the whole table in one cell" if len(rows) == 1 and len(rows[0]) == 1 else
               "the grid read has no cells in most rows" if numbered and sum(len(r) == 1 for r in numbered) > len(numbered) / 2 else
               loop_check("\n".join(CELL_SEPARATOR.join(r) for r in rows), height))
    if problem:
        merged = [auto_cells(line) for line in _corrected_lines(corrected)]
        check = f"{problem}: the corrected text is split into cells by its spacing, check every row's cells."
        return html_table(merged), check, {"problem": problem, "notes": 1}

    merged, notes = merge_corrected(rows, corrected)
    text = html_table(merged)
    check = "\n".join(notes) if notes else "Grid and corrected text agree on every row."
    return text, check, {"problem": None, "notes": len(notes)}


def _create_project(url: str, headers: dict) -> int:
    resp = requests.post(f"{url}/api/projects/", headers=headers, timeout=60,
                         json={"title": PROJECT_TITLE, "description": PROJECT_DESCRIPTION, "label_config": LABEL_CONFIG})
    resp.raise_for_status()
    return resp.json()["id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-project", type=int, help="Project with the corrected transcriptions (default: LS_PROJECT_ID)")
    parser.add_argument("--target-project", type=int, help="Project to add the grid tasks to (default: LS_GRID_PROJECT_ID)")
    parser.add_argument("--create-project", action="store_true", help=f"Create the target project ('{PROJECT_TITLE}') when none is given")
    parser.add_argument("--glm-url", default=DEFAULT_GLM_URL, help="GLM-OCR server (default: %(default)s)")
    parser.add_argument("--limit", type=int, help="Only the first N table tasks (to try it out)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Where the dry run writes its tasks (default: %(default)s)")
    parser.add_argument("--commit", action="store_true", help="Import the tasks into Label Studio (without: dry run)")
    args = parser.parse_args()

    load_dotenv(Path(".env"))
    url = (os.environ.get("LS_URL") or _LS_URL_DEFAULT).rstrip("/")
    token = os.environ.get("LS_TOKEN") or ""
    if not token:
        raise SystemExit("LS_TOKEN is not set (see .env.example)")
    headers = {"Authorization": f"Token {token}"}
    source = args.source_project or int(os.environ.get("LS_PROJECT_ID") or 0)
    if not source:
        raise SystemExit("No source project: pass --source-project or set LS_PROJECT_ID")
    target = args.target_project or int(os.environ.get("LS_GRID_PROJECT_ID") or 0) or None
    if args.commit and not target and not args.create_project:
        raise SystemExit("No target project: pass --target-project, set LS_GRID_PROJECT_ID, or use --create-project")

    print(f"Reading the tasks of project {source} ...")
    resp = requests.get(f"{url}/api/projects/{source}/export", headers=headers, params={"exportType": "JSON"}, timeout=300)
    resp.raise_for_status()
    tasks = [(task, _annotation_text(task)) for task in resp.json() if TABLE_MARK in task["data"].get("captioning", "")]
    tasks = [(task, text) for task, text in tasks if text]
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"{len(tasks)} table task(s) with a corrected transcription")

    source_client = LabelStudioClient(url, token, source)
    images = [Image.open(io.BytesIO(source_client.download_file(task["data"]["captioning"]))).convert("RGB") for task, _ in tasks]

    from src.processors.record_processor.utils.glm_ocr_engine import GLMOCREngine
    engine = GLMOCREngine(base_url=args.glm_url)
    if not engine.uses_server:
        raise SystemExit(f"The GLM-OCR server at {args.glm_url} is not reachable, start it with src/utils/start_glm_ocr_vllm.sh")
    start = time.monotonic()
    grids = engine.ocr_many(images, prompt=GRID_OCR_PROMPT, max_new_tokens=GRID_MAX_NEW_TOKENS, raw=True)
    print(f"Grid read of {len(images)} table(s) in {time.monotonic() - start:.0f}s")

    out_tasks, summary = [], {"tables": len(tasks), "all_rows_agree": 0, "with_notes": 0, "no_grid": 0}
    for (task, corrected), image, grid in zip(tasks, images, grids):
        text, check, stats = preannotate(task, corrected, grid, image.height)
        summary["no_grid"] += bool(stats["problem"])
        summary["all_rows_agree"] += not stats["problem"] and not stats["notes"]
        summary["with_notes"] += not stats["problem"] and bool(stats["notes"])
        name = Path(task["data"]["captioning"]).name.split("-", 1)[-1]
        out_tasks.append({
            "data": {"captioning": task["data"]["captioning"], "check": check, "source_task": task["id"],
                     "file": name, "grid_raw": grid, "corrected_plain": corrected,
                     "table_html": preview_html(text)},  # shown rendered next to the text box (HyperText)
            "predictions": [text_to_prediction(text, model_version=f"glm-ocr grid + project {source} correction")],
        })
    print(f"{summary['all_rows_agree']} table(s) where the grid and the corrected text agree on every row, "
          f"{summary['with_notes']} with rows to check, {summary['no_grid']} without a usable grid read")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tasks.json").write_text(json.dumps(out_tasks, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(args.output / "preview.txt", "w", encoding="utf-8") as f:
        for task in out_tasks:
            f.write(f"=== {task['data']['file']} (source task {task['data']['source_task']})\n"
                    f"{task['predictions'][0]['result'][0]['value']['text'][0]}\n--- check\n{task['data']['check']}\n\n")
    print(f"Tasks written to {args.output / 'tasks.json'}, readable preview in {args.output / 'preview.txt'}")

    if not args.commit:
        print("Dry run: nothing imported (add --commit).")
        return
    if not target:
        target = _create_project(url, headers)
        print(f"Created project {target} '{PROJECT_TITLE}' - put LS_GRID_PROJECT_ID={target} in .env to add to it later")
    result = LabelStudioClient(url, token, target).import_tasks(out_tasks)
    print(f"Imported into project {target}: {result.get('task_count', len(out_tasks))} task(s)")


if __name__ == "__main__":
    main()
