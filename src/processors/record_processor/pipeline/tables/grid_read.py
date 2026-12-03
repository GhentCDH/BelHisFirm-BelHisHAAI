""" GLM-OCR's grid read of a table crop: the "Table Recognition:" prompt, answered with an HTML table (one <tr> per
printed row, one <td> per printed column). The fine-tuned checkpoint (GhentCDH/GLM-BelHisFirm-OCR-Tabular, trained on the table annotator's
corrections, see src/utils/glm_training) reads the rows and columns far better than its plain transcription shows
them (held-out tables: 0.78 of the cells in the right row and column, against 0.39 before), while the plain read is
still the more exact one for the text itself. The structure sub-stage therefore gets both: the text and numbers from
the plain read, which value belongs in which row and column from the grid.

Also used by the Label Studio tools (src/utils/labelstudio_preannotate/table_grid.py) and the fine-tuning scripts.
"""

from __future__ import annotations

import html
from html.parser import HTMLParser

GRID_OCR_PROMPT = "Table Recognition:"
GRID_MAX_NEW_TOKENS = 4096  # HTML takes about twice the tokens of the same table as plain text
CELL_SEPARATOR = " | "

LINE_HEIGHT_PX = 20         # a printed table row is at least this high: more lines than height / this is a loop
MIN_LINE_LIMIT = 10
MAX_REPEATED_LINES = 20     # more of one same line in a row is a loop


class _Cells(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows: list[list[str]] = []
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append(" ".join("".join(self.cell).split()))
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def grid_rows(raw: str) -> list[list[str]]:
    """ The cells per row of a grid read (GLM-OCR's HTML), [] when it holds no table. Its "》" is the printed "»". """

    if "<table" not in raw:
        return []
    parser = _Cells()
    parser.feed(raw.replace("》", "»").replace("《", "«"))
    return [[html.unescape(cell) for cell in row] for row in parser.rows if any(row)]


def rows_to_text(rows: list[list[str]]) -> str:
    """ ROWS as text: one row per line, cells separated by CELL_SEPARATOR. """

    return "\n".join(CELL_SEPARATOR.join(row).strip() for row in rows)


def rows_to_html(rows: list[list[str]]) -> str:
    """ ROWS as the HTML table GLM-OCR's "Table Recognition:" prompt answers with (the training target). """

    return '<table border="1">' + "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell, quote=False)}</td>" for cell in row) + "</tr>" for row in rows
    ) + "</table>"


def loop_check(text: str, height: int) -> str | None:
    """ Why TEXT, the read of a crop HEIGHT pixels high, is a repetition loop, or None. """

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    run = longest = 1 if lines else 0
    for previous, line in zip(lines, lines[1:]):
        run = run + 1 if line == previous else 1
        longest = max(longest, run)
    limit = max(MIN_LINE_LIMIT, height // LINE_HEIGHT_PX)
    if len(lines) > limit or longest > MAX_REPEATED_LINES:
        return (f"repetition loop: {len(lines)} lines for a crop of {height}px (at most {limit} fit), "
                f"the same line up to {longest} times in a row")
    return None


def usable_grid(raw: str, height: int) -> tuple[list[list[str]] | None, str | None]:
    """ (the rows of the grid read RAW of a crop HEIGHT pixels high, None) when it can guide the structuring, else
        (None, why not): no table, the whole table in one cell, or a repetition loop. """

    rows = grid_rows(raw)
    if not rows:
        return None, "no table in the grid read"
    if len(rows) == 1 and len(rows[0]) == 1:
        return None, "the grid read has the whole table in one cell"
    if problem := loop_check(rows_to_text(rows), height):
        return None, f"grid read: {problem}"
    return rows, None
