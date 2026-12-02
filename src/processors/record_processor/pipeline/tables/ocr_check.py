"""Flags a table transcription that GLM-OCR read column by column instead of row by row.

That happens with table layouts the (fine-tuned) model has not seen, e.g. a concession table with merged cells or a
list of shareholders in ruled columns: it then writes one cell per line ("Noms des actionnaires.", "Nombre des
actions.", ..., "Anton.", "Stelzengrün.", ...), and the rows can't be rebuilt from the text. Such a table is still
structured, but its JSON and the tables index carry a warning, so it can be checked by hand or added to the
GLM-OCR training data.

A row of a table is a label with its values on one line ("108 Prairie. 22 59", "Loyers 2,232 60"); a column-wise
reading is mostly short lines that hold either text or a number. On the 1912 test pages the two such tables have
0% and 25% of their lines with text and a number together, every other table at least 67%.

Also cleans a plain read before it is structured (clean_plain_read): GLM-OCR sometimes gets stuck on the last row of a
table and writes it again and again until its token limit cuts it off mid-line ("Dawans, Jules, à Liège. 1 500" 45
times, then "Dawans, Jules, à Li"). The structuring model then goes on repeating that row until its own limit, and the
table fails. Such a loop is cut back to one copy of the row and the table gets an ocr_warning. On the 1880 run (1,582
tables) 4 reads ended in such a loop, none of the other reads ended in 3 or more identical lines. A run of identical
lines inside a table (16 shareholders with the same numbers, a numbers-only column) is left as it is.
"""

from __future__ import annotations

import re

MIN_LINES = 10            # a small table (a caption, two items and a total) has too few lines to tell
MIN_SHORT_SHARE = 0.6     # at least this share of the lines has at most SHORT_WORDS words
SHORT_WORDS = 3
MAX_ROW_SHARE = 0.3       # and at most this share has text and a number on the same line

TEXT = re.compile(r"[A-Za-zÀ-ÿ]{2}")
NUMBER = re.compile(r"\d")

MIN_LOOP_LINES = 3        # identical last lines, ending in a cut-off copy of that line: a loop
LONG_LOOP_LINES = 10      # this many identical last lines are a loop even when the read is not cut off
CODE_FENCE = re.compile(r"^```\w*$")  # a stray Markdown fence line GLM-OCR sometimes writes around its answer


def column_wise_reading(text: str) -> str | None:
    """ Why the table transcription TEXT looks read column by column, or None when it looks read row by row. """

    lines = [line.strip() for line in text.splitlines() if line.strip() and not set(line.strip()) <= set("- ")]
    if len(lines) < MIN_LINES:
        return None
    short = sum(len(line.split()) <= SHORT_WORDS for line in lines) / len(lines)
    rows = sum(bool(TEXT.search(line) and NUMBER.search(line)) for line in lines) / len(lines)
    if short >= MIN_SHORT_SHARE and rows <= MAX_ROW_SHARE:
        return (f"read column by column: {short:.0%} of {len(lines)} lines have at most {SHORT_WORDS} words, only "
                f"{rows:.0%} hold text and a number together (a table row does) - check the transcription, or add "
                f"this table to the GLM-OCR training data")
    return None


def clean_plain_read(text: str) -> tuple[str, str | None]:
    """ The plain read TEXT without stray Markdown fence lines and with a repetition loop at its end cut back to one
        copy of the repeated line, and why it was cut (None when there was no loop). """

    lines = [line for line in text.splitlines() if not CODE_FENCE.match(line.strip())]
    filled = [k for k, line in enumerate(lines) if line.strip()]
    if len(filled) < MIN_LOOP_LINES:
        return "\n".join(lines).strip(), None

    last, before = lines[filled[-1]].strip(), lines[filled[-2]].strip()
    cut_off = last != before and before.startswith(last)  # the read stopped in the middle of another copy
    if cut_off:
        filled = filled[:-1]
    repeated = lines[filled[-1]].strip()
    run = 1
    while run < len(filled) and lines[filled[-1 - run]].strip() == repeated:
        run += 1
    if run < LONG_LOOP_LINES and not (cut_off and run >= MIN_LOOP_LINES):
        return "\n".join(lines).strip(), None

    kept = lines[:filled[-run] + 1]
    return "\n".join(kept).strip(), (
        f"repetition loop at the end of the plain read: \"{repeated[:60]}\" {run} times"
        + (" until it was cut off" if cut_off else "") + ", cut back to one copy - rows after it may be missing")


def ocr_warning(text: str) -> str | None:
    """ Everything that is off in the plain read TEXT (a repetition loop at its end, a column-wise reading), None
        when nothing is. """

    cleaned, loop = clean_plain_read(text)
    warnings = [warning for warning in (loop, column_wise_reading(cleaned)) if warning]
    return "; ".join(warnings) or None
