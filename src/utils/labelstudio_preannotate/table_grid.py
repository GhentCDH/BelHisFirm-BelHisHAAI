"""GLM-OCR's grid read of a table ("Table Recognition:", HTML cells) and its merge with a plain-text transcription.

Used by preannotate_table_grid.py to pre-fill grid transcriptions from the corrected plain texts of the GLM-OCR
fine-tune project. The grid read gets the columns and headers right, but sometimes drops the separators of numbers
("42655330"), shifts amounts up a row at a subtotal printed on its own line, or answers with no table at all; the
plain text has the numbers as printed. merge() matches each grid row to a plain-text line with the same digits and
about the same label, and gives the row the plain text's numbers. Tested on 49 tables (1912/III and 1880): the
reads agree on every row of 38.

choose() is the decision rule worked out for using two reads in the pipeline (not used there now).

Rows as text: one row per line, cells separated by " | " (rows_to_text / text_to_rows); rows_to_html gives the
HTML GLM-OCR answers "Table Recognition:" with, the target for fine-tuning.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from src.processors.record_processor.pipeline.tables.ocr_check import column_wise_reading

# The grid read itself lives with the pipeline, which uses it too; re-exported here for the Label Studio tools
from src.processors.record_processor.pipeline.tables.grid_read import (  # noqa: F401
    CELL_SEPARATOR, GRID_MAX_NEW_TOKENS, GRID_OCR_PROMPT, LINE_HEIGHT_PX, MAX_REPEATED_LINES, MIN_LINE_LIMIT, grid_rows,
    loop_check, rows_to_html, rows_to_text)

MIN_AGREEMENT = 0.9         # share of the grid's rows with numbers that the plain text must confirm for a merge
LOOKAHEAD = 6               # plain-text lines a grid row may be ahead of (subtotal and rule lines in between)
MIN_LABEL_SIMILARITY = 0.8


# -- reading the reads --

def text_to_rows(text: str) -> list[list[str]]:
    """ The inverse of rows_to_text: one row per line, cells split on "|" (as written in Label Studio). """

    return [[cell.strip() for cell in line.split("|")] for line in text.splitlines() if line.strip()]


# -- checks --

def digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _letters(s: str) -> str:
    return re.sub(r"[^a-zà-ÿ]", "", s.lower().replace("fr.", ""))


def same_label(a: str, b: str) -> bool:
    a, b = _letters(a), _letters(b)
    return a == b or (bool(a) and bool(b) and SequenceMatcher(None, a, b).ratio() >= MIN_LABEL_SIMILARITY)


def _format_cell(cell: str, plain_line: str, offset: int) -> tuple[str, int]:
    """ CELL with its number part (first to last digit) as PLAIN_LINE prints it, whose digits from OFFSET on are this
        cell's; returns (cell, offset after its digits). """

    count = len(digits(cell))
    if not count:
        return cell, offset
    positions = [i for i, c in enumerate(plain_line) if c.isdigit()][offset:offset + count]
    printed = plain_line[positions[0]:positions[-1] + 1]
    first = re.search(r"\d", cell).start()
    last = max(m.end() for m in re.finditer(r"\d", cell))
    after = plain_line[positions[-1] + 1:]
    if re.fullmatch(r"[\d\s,.]+", cell[first:last]) and not cell[last:].strip() and re.match(r"\s*»", after):
        printed += " »"  # the centimes, printed as » next to the number
    return cell[:first] + printed + cell[last:], offset + count


def merge(rows: list[list[str]], plain: str) -> tuple[list[list[str]], dict]:
    """ The grid ROWS with their numbers as the PLAIN text prints them. Each grid row with digits is matched to the
        next plain-text line (up to LOOKAHEAD ahead) with the same digits and about the same label. Returns the rows
        and {"rows_with_numbers", "agreed", "grid_only": rows the plain text doesn't have, "plain_only": lines
        the grid doesn't have}. """

    lines = [line.strip() for line in plain.splitlines() if digits(line)]
    pointer = 0
    merged, grid_only, plain_only = [], [], []
    with_numbers = agreed = 0
    for row in rows:
        row_digits = digits("".join(row))
        if not row_digits:
            merged.append(row)
            continue
        with_numbers += 1
        match = next((i for i in range(pointer, min(pointer + LOOKAHEAD, len(lines)))
                      if digits(lines[i]) == row_digits and same_label(lines[i], " ".join(row))), None)
        if match is None:
            grid_only.append(CELL_SEPARATOR.join(row))
            merged.append(row)
            continue
        agreed += 1
        plain_only.extend(lines[pointer:match])
        pointer = match + 1
        cells, offset = [], 0
        for cell in row:
            cell, offset = _format_cell(cell, lines[match], offset)
            cells.append(cell)
        merged.append(cells)
    plain_only.extend(lines[pointer:])
    return merged, {"rows_with_numbers": with_numbers, "agreed": agreed, "grid_only": grid_only, "plain_only": plain_only}


# -- the choice --

def choose(plain: str, grid_raw: str, height: int) -> tuple[str | None, dict]:
    """ The text to structure from the two reads of a crop HEIGHT pixels high (None when neither is usable), and the
        check that decided it: {"source": "merged"/"grid"/"plain"/None, "reason", "plain_problem", "grid_problem",
        "rows_with_numbers", "agreed", "grid_only", "plain_only", "warning"}. """

    rows = grid_rows(grid_raw)
    plain_problem = loop_check(plain, height) or column_wise_reading(plain)
    grid_problem = ("no table in the answer" if not rows else
                    "the whole table in one cell" if len(rows) == 1 and len(rows[0]) == 1 else
                    loop_check(rows_to_text(rows), height))
    check = {"source": None, "reason": "", "plain_problem": plain_problem, "grid_problem": grid_problem,
             "rows_with_numbers": None, "agreed": None, "grid_only": [], "plain_only": [], "warning": None}

    if grid_problem and plain_problem:
        check.update(reason="neither read is usable",
                     warning=f"both GLM-OCR reads failed (plain: {plain_problem}; grid: {grid_problem})")
        return None, check
    if grid_problem:
        check.update(source="plain", reason=f"grid read unusable: {grid_problem}")
        return plain.strip(), check
    if plain_problem:
        check.update(source="grid", reason=f"plain read unusable: {plain_problem}",
                     warning=f"from the grid read only, its numbers not confirmed by a second read (plain read: {plain_problem})")
        return rows_to_text(rows), check

    merged, agreement = merge(rows, plain)
    check.update(agreement)
    share = agreement["agreed"] / agreement["rows_with_numbers"] if agreement["rows_with_numbers"] else 1.0
    differ = len(agreement["grid_only"]) + len(agreement["plain_only"])
    if share >= MIN_AGREEMENT:
        check.update(source="merged", reason=f"{agreement['agreed']}/{agreement['rows_with_numbers']} rows agree")
        if differ:
            check["warning"] = (f"{differ} row(s) differ between the two reads, check them: "
                                + "; ".join(agreement["grid_only"] + agreement["plain_only"])[:500])
        return rows_to_text(merged), check
    check.update(source="plain", reason=f"only {agreement['agreed']}/{agreement['rows_with_numbers']} rows agree",
                 warning=(f"the reads disagree on {differ} row(s), the plain read is used (the grid read shifts rows "
                          f"or misses some), check: " + "; ".join(agreement["grid_only"] + agreement["plain_only"])[:500]))
    return plain.strip(), check
