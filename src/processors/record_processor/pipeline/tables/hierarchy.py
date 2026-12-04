"""Checks and repairs the hierarchy of a generic table's rows (a financial statement) after structuring.

The model is asked to follow these rules (prompt.py, STEP 3.3), but strict JSON-schema decoding can only enforce the
shape of a single row, not how rows relate. So after structuring every row's "parent" is checked against them:

    row_type     parent
    header       always ""
    section      always "" (a section never belongs to another section)
    subsection   a section or subsection above it
    item         the nearest open section or subsection above it, "" before the first section
    subtotal     a section or subsection above it
    total        always "" (a total never belongs to a section)

and a currency the model left in a label ("Fr." as the label of a total) is moved to the amount it belongs to.
Every change is returned as a fix, which the table JSON keeps under "hierarchy_fixes".
"""

from __future__ import annotations

import copy
import re
from typing import Any

# A label that is nothing but a printed currency, e.g. "Fr.", "fr", "frs.", "Mk.", "£"
CURRENCY_LABEL = re.compile(r"^\s*(fr|frs|francs?|fl|mk|marks?|£|\$|ƒ)\.?\s*$", re.IGNORECASE)

TOP_LEVEL = {"header", "section", "total"}
OPENERS = {"section", "subsection"}


def fix_hierarchy(rows: list[dict[str, Any]], text: str | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """ ROWS (generic_table rows: row_type, label, values, parent) repaired to follow the hierarchy rules above, and
        the fixes made: {"row", "field", "from", "to", "rule"} each (a dropped row: field "row"). The input is not
        changed. With the table's OCR TEXT, first:
        - a subtotal whose amount occurs more often in the rows than in TEXT is a row the page doesn't have (the
          model turned one printed line into a subtotal and a total, or added a subtotal under a single item): it
          is dropped
        - a total with neither label nor amount is a row the page doesn't have (the model closed the table with an
          empty one): it is dropped
        Then, with or without TEXT:
        - the last amount of a table without a total is its total, not a subtotal (a table ends in one printed
          final amount, the Actif or Débit of a statement)

        Then it walks the rows top to bottom with the open sections and subsections as a stack (outermost first):
        - header, section, total: parent "". A section clears the stack and opens itself, a total (the amount of the
          whole table) closes everything.
        - subsection: its parent has to be open (on the stack); otherwise the innermost open one. With nothing open
          it can't belong to anything, so it becomes a section. It closes the stack above its parent and opens itself.
        - item: its parent has to be open; otherwise the innermost open one, or "" when nothing is open.
        - subtotal: its parent has to be open; otherwise the innermost open one. With nothing open it becomes a total
          when no amount row follows, else an item.
    """

    rows = copy.deepcopy(rows)
    fixes: list[dict[str, Any]] = []

    if text is not None:
        rows = _drop_invented_subtotals(rows, text, fixes)
    # a total row with neither label nor amount is not printed (the model closed the table with an empty one)
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        if row.get("row_type") == "total" and not (row.get("label") or "").strip() \
                and not any(re.search(r"\d", amount) for amount in _amounts(row)):
            fixes.append({"row": index, "field": "row", "from": row, "to": None,
                          "rule": "a total without label or amount is not a printed row"})
            rows = rows[:index] + rows[index + 1:]
    amount_rows = [index for index, row in enumerate(rows) if row.get("values")]
    if amount_rows and rows[amount_rows[-1]].get("row_type") == "subtotal" and not any(r.get("row_type") == "total" for r in rows):
        fixes.append({"row": amount_rows[-1], "field": "row_type", "from": "subtotal", "to": "total",
                      "rule": "the last amount of a table without a total is its total"})
        rows[amount_rows[-1]]["row_type"] = "total"

    def change(index: int, field: str, new: Any, rule: str) -> None:
        old = rows[index].get(field)
        if old != new:
            fixes.append({"row": index, "field": field, "from": old, "to": new, "rule": rule})
            rows[index][field] = new

    stack: list[str] = []  # labels of the open section (first) and subsections

    for index, row in enumerate(rows):
        row.setdefault("parent", "")
        _move_currency_from_label(rows, index, change)
        kind = row.get("row_type")

        if kind == "subtotal" and not stack:
            follows = any(r.get("values") for r in rows[index + 1:])
            change(index, "row_type", "item" if follows else "total",
                   "a subtotal belongs to a section or subsection, there is none above it")
            kind = row["row_type"]
        if kind == "subsection" and not stack:
            change(index, "row_type", "section", "a subsection belongs to a section or subsection, there is none above it")
            kind = "section"

        if kind in TOP_LEVEL:
            change(index, "parent", "", f"a {kind} never belongs to a section")
            if kind == "section":
                stack = [row.get("label", "")]
            elif kind == "total":
                stack = []
            continue

        parent = row.get("parent", "")
        if parent not in stack:
            innermost = stack[-1] if stack else ""
            reason = "not a section or subsection above it" if parent else "none given"
            article = "an" if kind == "item" else "a"
            change(index, "parent", innermost, f"{article} {kind} belongs to the nearest open section or subsection ({reason})")
        elif kind == "item" and not parent and stack:
            change(index, "parent", stack[-1], "an item after a section belongs to the nearest open section or subsection")

        if kind == "subsection":
            stack = stack[:stack.index(row["parent"]) + 1] + [row.get("label", "")]

    return rows, fixes


def _amounts(row: dict[str, Any]) -> list[str]:
    return [value.get("amount", "") if isinstance(value, dict) else str(value) for value in row.get("values") or []]


def _drop_invented_subtotals(rows: list[dict[str, Any]], text: str, fixes: list) -> list[dict[str, Any]]:
    """ ROWS without the subtotals whose amount occurs more often in the rows than in TEXT, last first. """

    # any run of whitespace in the amount matches any run in the text: the plain read prints "1,020,000  »"
    printed = lambda amount: len(re.findall(r"(?<![\d,.])" + r"\s+".join(map(re.escape, amount.split()))
                                            + r"(?![\d,])", text))
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        amounts = [amount for amount in _amounts(row) if re.search(r"\d", amount)]
        if row.get("row_type") != "subtotal" or not amounts:
            continue
        in_rows = sum(_amounts(other).count(amounts[0]) for other in rows)
        if in_rows > printed(amounts[0]):
            fixes.append({"row": index, "field": "row", "from": row, "to": None,
                          "rule": f"a subtotal of {amounts[0]} that the text doesn't have: printed {printed(amounts[0])}x, "
                                  f"in the rows {in_rows}x"})
            rows = rows[:index] + rows[index + 1:]
    return rows


def _move_currency_from_label(rows: list[dict[str, Any]], index: int, change) -> None:
    """ A label that is only a currency ("Fr.") goes to the row's first amount without a currency, the label then
        becomes empty: the currency belongs to the amount (prompt.py, STEP 3.4). """

    row = rows[index]
    label = row.get("label", "")
    values = row.get("values") or []
    if not CURRENCY_LABEL.match(label or "") or not values:
        return
    for number, value in enumerate(values):
        if isinstance(value, dict) and not value.get("currency"):
            new_values = copy.deepcopy(values)
            new_values[number]["currency"] = label.strip()
            change(index, "values", new_values, "the currency in the label belongs to the amount")
            change(index, "label", "", "the currency in the label belongs to the amount")
            return
