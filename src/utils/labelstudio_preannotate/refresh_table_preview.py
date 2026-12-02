"""Refresh the rendered table preview of the table grid project from the corrections submitted so far, and check
their HTML.

The preview next to the text box ($table_html, see preannotate_table_grid.py) is task data, fixed at import: it
shows the pre-filled table, never what was typed. Run this after correcting a batch: for every task with a
submitted annotation it renders that annotation into the preview, and checks its HTML (balanced <table>, <tr>,
<td> tags, no text outside a cell, every row with the same number of cells). Problems are printed and put at the
top of the task's "Check these rows". Reopen a task to see its corrected table.

Runs outside Label Studio, over its API (LS_URL, LS_TOKEN and LS_GRID_PROJECT_ID in .env).

Usage:
    uv run python -m src.utils.labelstudio_preannotate.refresh_table_preview
    uv run python -m src.utils.labelstudio_preannotate.refresh_table_preview --dry-run   # only check, change nothing
"""

from __future__ import annotations

import argparse
import os
import re
from collections import Counter
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.utils.labelstudio_preannotate.preannotate_table_grid import _annotation_text, preview_html
from src.utils.labelstudio_preannotate.table_grid import grid_rows

HTML_CHECK_MARK = "HTML: "  # the lines this script puts in "check", replaced on every run


def html_problems(table: str) -> list[str]:
    """ What is wrong with the HTML table TABLE, [] when nothing. """

    problems = []
    for tag in ("table", "tr", "td"):
        opened, closed = len(re.findall(rf"<{tag}\b", table)), len(re.findall(rf"</{tag}>", table))
        if opened != closed:
            problems.append(f"{opened} <{tag}> but {closed} </{tag}>")
    outside = re.sub(r"<td\b[^>]*>.*?</td>", "", table, flags=re.S)
    outside = re.sub(r"</?(table|tr)\b[^>]*>", "", outside).strip()
    if outside:
        problems.append(f"text outside a cell: {outside[:80]!r}")
    rows = grid_rows(table)
    if not rows:
        problems.append("no rows found")
    else:
        counts = Counter(len(row) for row in rows)
        usual = counts.most_common(1)[0][0]
        for number, row in enumerate(rows, start=1):
            if len(row) != usual:
                problems.append(f"row {number} has {len(row)} cells, most rows {usual}: {' | '.join(row)[:80]}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=int, help="The table grid project (default: LS_GRID_PROJECT_ID)")
    parser.add_argument("--dry-run", action="store_true", help="Only check and print, change no task")
    args = parser.parse_args()

    load_dotenv(Path(".env"))
    url = (os.environ.get("LS_URL") or "http://localhost:8080").rstrip("/")
    token = os.environ.get("LS_TOKEN") or ""
    project = args.project or int(os.environ.get("LS_GRID_PROJECT_ID") or 0)
    if not token or not project:
        raise SystemExit("Set LS_TOKEN and LS_GRID_PROJECT_ID in .env (or pass --project)")
    headers = {"Authorization": f"Token {token}"}

    resp = requests.get(f"{url}/api/projects/{project}/export", headers=headers,
                        params={"exportType": "JSON", "download_all_tasks": "true"}, timeout=300)
    resp.raise_for_status()
    tasks = resp.json()

    corrected = refreshed = with_problems = 0
    for task in tasks:
        table = _annotation_text(task)
        if not table:
            continue
        corrected += 1
        problems = html_problems(table)
        name = task["data"].get("file") or task["id"]
        if problems:
            with_problems += 1
            print(f"task {task['id']} ({name}):\n  " + "\n  ".join(problems))

        old_check = "\n".join(line for line in (task["data"].get("check") or "").splitlines()
                              if not line.startswith(HTML_CHECK_MARK))
        check = "\n".join([HTML_CHECK_MARK + p for p in problems] + ([old_check] if old_check else []))
        data = {**task["data"], "table_html": preview_html(table), "check": check}
        if data != task["data"] and not args.dry_run:
            requests.patch(f"{url}/api/tasks/{task['id']}/", headers=headers, json={"data": data}, timeout=60).raise_for_status()
            refreshed += 1

    print(f"\n{len(tasks)} task(s), {corrected} with a submitted correction, {with_problems} of those with HTML problems"
          + ("" if args.dry_run else f"; {refreshed} preview(s) refreshed"))


if __name__ == "__main__":
    main()
