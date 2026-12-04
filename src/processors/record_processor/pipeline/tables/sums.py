""" Whether a structured financial statement adds up: its total equals its items and subtotals, every subtotal the
items above it. Checks the structure and the digits at once, without ground truth: an amount in the wrong column,
a subtotal taken for an item or a misread digit makes the sums fail.

Column by column (a statement with "columns", e.g. ACTIF | PASSIF or Fr. | Marks, adds up per column). A subtotal can
be a difference ("Perte des exercices antérieurs" minus "Bénéfice de l'année courante"), so the parts may be added or
subtracted. Not every failure is an error: a statement continued over several crops, or a misprint in the source, fails
too (on the 1880 test sample about a third of the statements with a total failed, most for those reasons).
"""

from __future__ import annotations

import re
from typing import Any

MAX_SIGNED_PARTS = 12  # more parts than this are only added up, not tried with every sign (2^11 combinations)


def to_cents(amount: str) -> int | None:
    """ "109,891 85" -> 10989185, "7,500 »" -> 750000, "»" or "" -> 0, None when it is not an amount. """

    text = " ".join(amount.replace("》", "»").split())
    if text in ("", "»", "-", "—"):
        return 0
    match = re.fullmatch(r"(\d{1,3}(?:[,.]\d{3})*|\d+)(?:\s+(\d{2}|»))?", text)
    if not match:
        return None
    cents = match.group(2)
    return int(re.sub(r"\D", "", match.group(1))) * 100 + (int(cents) if cents and cents != "»" else 0)


def adds_up(parts: list[int], target: int) -> bool:
    """ Whether PARTS, each added or subtracted (the first one added), make TARGET. """

    if sum(parts) == target:
        return True
    if not parts or len(parts) > MAX_SIGNED_PARTS:
        return False
    sums = {parts[0]}
    for part in parts[1:]:
        sums = {total + part for total in sums} | {total - part for total in sums}
    return target in sums


def _values(row: dict[str, Any]) -> list[str]:
    return [value.get("amount", "") if isinstance(value, dict) else str(value) for value in row.get("values") or []]


def _check_column(rows: list[dict[str, Any]], amounts: list[int | None], total: int) -> str | None:
    """ Why the AMOUNTS (one per row, None for none) of one column don't add up to TOTAL, None when they do. """

    top: list[int] = []    # amounts that count towards the total: items without a subtotal, and the subtotals
    open_: list[int] = []  # items since the last subtotal or (sub)section
    for row, amount in zip(rows, amounts):
        kind = row.get("row_type")
        if amount is None:
            if kind in ("section", "subsection"):
                top, open_ = top + open_, []
            continue
        if kind == "item" and not (row.get("label") or "").strip() and top + open_:
            # an amount without a label: the subtotal of the amounts above it when they add up to it
            before = top + open_
            if adds_up(open_, amount) or any(adds_up(before[k:], amount) for k in range(len(before) - 1)):
                kind = "subtotal"
        if kind == "subtotal":
            # the amounts just above it that it adds up: the open items first, else any run of the last amounts
            # (a subtotal of subtotals, or one over a subsection heading printed among its items)
            before = top + open_
            covered = next((k for k in [len(top)] + list(range(len(before) - 1, -1, -1))
                            if k < len(before) and adds_up(before[k:], amount)), None)
            if covered is None:
                return f"subtotal {amount / 100:,.2f} is not the sum of the {len(open_)} item(s) above it"
            top, open_ = before[:covered] + [amount], []
            continue
        else:
            open_.append(amount)
    if not adds_up(top + open_, total):
        return f"total {total / 100:,.2f} is not the sum of its items and subtotals ({sum(top + open_) / 100:,.2f})"
    return None


def check_sums(rows: list[dict[str, Any]]) -> dict[str, str]:
    """ {"result": "ok" | "fail" | "n/a", "reason": ...} for the rows of a generic table (a financial statement).
        "n/a" when there is nothing to check: no total, or an amount that isn't one. Only the first total is checked,
        against the rows above it. """

    totals = [k for k, row in enumerate(rows) if row.get("row_type") == "total" and any(re.search(r"\d", v) for v in _values(row))]
    if not totals:
        return {"result": "n/a", "reason": "no total"}
    rows = [row for row in rows[: totals[0] + 1] if row.get("row_type") != "header"]
    width = max(len(_values(row)) for row in rows)
    checked, failures = 0, []
    for column in range(width):
        amounts = []
        for row in rows:
            values = _values(row)
            value = values[column] if column < len(values) else ""
            cents = to_cents(value)
            if cents is None:
                return {"result": "n/a", "reason": f"{value!r} is not an amount"}
            amounts.append(cents if re.search(r"[\d»]", value) else None)
        total = amounts[-1]
        if total is None or not any(amount is not None for amount in amounts[:-1]):
            continue  # a column without a total, or with nothing but its total
        checked += 1
        if problem := _check_column(rows[:-1], amounts[:-1], total):
            failures.append(problem if width == 1 else f"column {column + 1}: {problem}")
    if not checked:
        return {"result": "n/a", "reason": "no column with amounts and a total"}
    if failures:
        return {"result": "fail", "reason": "; ".join(failures)}
    return {"result": "ok", "reason": f"{checked} column(s) add up"}
