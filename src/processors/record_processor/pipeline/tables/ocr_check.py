"""Flags a table transcription that GLM-OCR read column by column instead of row by row.

That happens with table layouts the (fine-tuned) model has not seen, e.g. a concession table with merged cells or a
list of shareholders in ruled columns: it then writes one cell per line ("Noms des actionnaires.", "Nombre des
actions.", ..., "Anton.", "Stelzengrün.", ...), and the rows can't be rebuilt from the text. Such a table is still
structured, but its JSON and the tables index carry a warning, so it can be checked by hand or added to the
GLM-OCR training data.

A row of a table is a label with its values on one line ("108 Prairie. 22 59", "Loyers 2,232 60"); a column-wise
reading is mostly short lines that hold either text or a number. On the 1912 test pages the two such tables have
0% and 25% of their lines with text and a number together, every other table at least 67%.
"""

from __future__ import annotations

import re

MIN_LINES = 10            # a small table (a caption, two items and a total) has too few lines to tell
MIN_SHORT_SHARE = 0.6     # at least this share of the lines has at most SHORT_WORDS words
SHORT_WORDS = 3
MAX_ROW_SHARE = 0.3       # and at most this share has text and a number on the same line

TEXT = re.compile(r"[A-Za-zÀ-ÿ]{2}")
NUMBER = re.compile(r"\d")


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
