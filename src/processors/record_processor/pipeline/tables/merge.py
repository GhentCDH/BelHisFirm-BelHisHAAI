""" One table out of GLM-OCR's two reads of a financial statement: the grid read (grid_read.py, "Table Recognition:")
gives the structure, i.e. which value stands in which row and column; the plain read gives the text, which it reads
more exactly, and the printed rules ("---"), which only it has.

Tested on 78 financial statements of the 1880 volume (output/glm_fin_grid_test). The two reads fail differently:
- the grid puts every amount of a two-column statement (ACTIF | PASSIF, Débiteurs | Créditeurs) in its column, using
  the "»" placeholders, while the plain read only lists the amounts of a line, so their column is lost
- the grid sometimes loses values the plain read has (a second amount column, a subtotal printed on the line of the
  last item) or leaves amounts inside a label cell (nested amounts on three levels)

So merge_reads first checks the grid (grid_problems). A grid without problems becomes the one table the structuring
model gets: the grid's rows and cells, with the plain read's text in them and its rules in between. A grid with
problems can't say where the values it lost belong (nothing tells in which column a lost amount stands), so that
table is structured from the plain read, with the grid as a hint only (vllm_client.structure_transcription).
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from .grid_read import CELL_SEPARATOR

# An amount as printed: "109,891 85", "7,500 »", "648 50", "12,000", "400". A bare number of 4+ digits without
# thousands separator is a year ("1879"), not an amount
_NUMBER = r"(?:\d{1,3}(?:[,.]\d{3})+|\d{1,3})"
_AMOUNT = rf"{_NUMBER}(?:\s+(?:\d{{2}}|»))?"
AMOUNT_CELL = re.compile(rf"^(?:(?:fr|frs|francs?|fl|mk)\.?\s*)?(?:{_AMOUNT}|»|-|—)$", re.IGNORECASE)
# The tokens of the amounts a line ends in: "Débiteurs et créanciers divers 48,702 91 12,611 38"
_TOKEN = re.compile(rf"{_NUMBER}|»")
_CENTS = re.compile(r"\d{2}|»")
RULE = re.compile(r"^\s*-{3,}\s*")
MIN_ROW_SIMILARITY = 0.45   # a grid row and a plain line below this are not the same printed row
MIN_LABEL_SIMILARITY = 0.8  # the plain read's label replaces the grid's only when this close (the same words)
MIN_AMOUNT_SIMILARITY = 0.7  # two amounts' digits this close are the same amount, read differently


@dataclass
class Merged:
    """ The result of merge_reads. """

    problems: list[str]                     # why the grid can't lead (grid_problems), empty when it can
    rows: list[list[str]] = field(default_factory=list)       # the grid's cells, with the plain read's text
    rule_above: list[bool] = field(default_factory=list)      # a printed rule above each row
    rule_below_last: bool = False
    corrections: list[dict] = field(default_factory=list)     # cell text taken from the plain read: row, cell, from, to

    @property
    def usable(self) -> bool:
        return not self.problems and bool(self.rows)

    def text(self) -> str:
        """ The table as the structuring model gets it: one row per line, cells separated by CELL_SEPARATOR (empty
            cells kept, so every value stands in its column), a printed rule as a line "---". """

        lines = []
        for cells, rule in zip(self.rows, self.rule_above):
            if rule:
                lines.append("---")
            if not any(is_amount(cell) and _digits(cell) for cell in cells):
                # a heading or label row without amounts: its empty cells after the text say nothing, and make a
                # heading over one amount column ("DOIT. |") look like the heading of a column of its own
                while len(cells) > 1 and not cells[-1]:
                    cells = cells[:-1]
            lines.append(CELL_SEPARATOR.join(cells).strip())
        if self.rule_below_last:
            lines.append("---")
        return "\n".join(lines)


def _norm(text: str) -> str:
    return " ".join(text.replace("》", "»").replace("’", "'").split())


def _key(text: str) -> str:
    """ TEXT for comparing two reads: lower case, letters and digits only. """
    return re.sub(r"[^0-9a-zà-ÿ]", "", text.lower())


def _digits(amount: str) -> str:
    return re.sub(r"\D", "", amount)


def is_amount(cell: str) -> bool:
    return bool(AMOUNT_CELL.match(_norm(cell)))


def split_line(line: str) -> tuple[str, list[str], bool]:
    """ A plain read's line as (label, the amounts it ends in, whether it starts with a rule "---"). """

    line = _norm(line)
    rule = bool(RULE.match(line))
    tokens = RULE.sub("", line).split()
    # the numbers the line ends in, read left to right: a number and its centimes ("90") or "»" are one amount,
    # a "»" on its own is an empty column ("20,949 90 »" is 20,949.90 and an empty column, "121 »" is 121 francs)
    start = len(tokens)
    while start and _TOKEN.fullmatch(tokens[start - 1]):
        start -= 1
    tail, amounts = tokens[start:], []
    k = 0
    while k < len(tail):
        if tail[k] != "»" and k + 1 < len(tail) and _CENTS.fullmatch(tail[k + 1]):
            amounts.append(f"{tail[k]} {tail[k + 1]}")
            k += 2
        else:
            amounts.append(tail[k])
            k += 1
    # a bare small number before the amounts belongs to the label: "Travaux du puits n° 4 33,926 47"
    while len(amounts) > 1 and re.fullmatch(r"\d{1,3}", amounts[0]):
        start += 1
        amounts.pop(0)
    return " ".join(tokens[:start]), amounts, rule


def _similarity(a: str, b: str) -> float:
    a, b = _key(a), _key(b)
    if not a or not b:
        return 1.0 if a == b else 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _align(grid: list[list[str]], lines: list[str]) -> list[list[int]]:
    """ For every grid row the plain lines that are the same printed row (one, two for a label the plain read wraps
        over two lines, or none), keeping the order of both: the alignment with the highest summed similarity. """

    rows = [" ".join(cells) for cells in grid]
    n, m = len(rows), len(lines)
    NEG = float("-inf")
    best = [[NEG] * (m + 1) for _ in range(n + 1)]
    step: list[list[tuple | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if best[i][j] == NEG:
                continue
            moves = [(i + 1, j, 0.0, []), (i, j + 1, 0.0, None)]  # a grid row without a line, a line without a row
            if i < n and j < m:
                score = _similarity(rows[i], lines[j])
                if score >= MIN_ROW_SIMILARITY:
                    moves.append((i + 1, j + 1, score, [j]))
            if i < n and j + 1 < m:
                score = _similarity(rows[i], lines[j] + " " + lines[j + 1])
                if score >= MIN_ROW_SIMILARITY:
                    moves.append((i + 1, j + 2, score + 0.01, [j, j + 1]))
            for ni, nj, gain, matched in moves:
                if ni <= n and nj <= m and best[i][j] + gain > best[ni][nj]:
                    best[ni][nj] = best[i][j] + gain
                    step[ni][nj] = (i, j, matched)
    out: list[list[int]] = [[] for _ in range(n)]
    i, j = n, m
    while (i, j) != (0, 0):
        pi, pj, matched = step[i][j]
        if matched is not None and pi < i:
            out[pi] = matched
        i, j = pi, pj
    return out


def merge_reads(grid: list[list[str]] | None, plain_text: str) -> Merged:
    """ The grid read GRID (grid_read.grid_rows) and the plain read PLAIN_TEXT of one table as one table (Merged),
        or why the grid can't lead (Merged.problems): see grid_problems in the module docstring. """

    if not grid:
        return Merged(problems=["no usable grid read"])
    grid = [[_norm(cell) for cell in row] for row in grid]
    lines = [line for line in plain_text.splitlines() if _norm(line)]
    rule_only = [bool(RULE.match(_norm(line))) and not RULE.sub("", _norm(line)) for line in lines]
    content = [k for k, rule in enumerate(rule_only) if not rule]
    parsed = [split_line(lines[k]) for k in content]
    matched = _align(grid, [_norm(lines[k]) for k in content])

    problems = []
    if any(cell and RULE.match(cell) for row in grid for cell in row):
        problems.append("a printed rule (---) inside a grid cell")
    # an amount with thousands separator or centimes: a bare small number in a label is a number ("puits n° 4")
    real = lambda amount: bool(re.search(r"[\d][,.\s]\d|\s»", amount))
    in_label = [cell for row in grid for cell in row if cell and not is_amount(cell)
                and any(real(a) for a in split_line(cell)[1])]
    if in_label:
        problems.append(f"{len(in_label)} grid cell(s) with an amount inside a label, e.g. {in_label[0]!r}")
    # a line of the plain read with amounts that no grid row is: the grid lost that row, unless its amounts are in
    # the grid all the same (the plain read put them in another order)
    in_grid = {_digits(cell) for row in grid for cell in row if is_amount(cell) and _digits(cell)}
    unmatched = [k for k in range(len(content)) if not any(k in ks for ks in matched)
                 and any(_digits(a) and _digits(a) not in in_grid for a in parsed[k][1])]
    if unmatched:
        problems.append(f"{len(unmatched)} line(s) of the plain read with an amount not in the grid, "
                        f"e.g. {_norm(lines[content[unmatched[0]]])!r}")

    merged = Merged(problems=problems)
    missing = []
    for r, (cells, ks) in enumerate(zip(grid, matched)):
        cells = list(cells)
        if ks:
            label = " ".join(parsed[k][0] for k in ks).strip()
            amounts = [a for k in ks for a in parsed[k][1] if _digits(a)]
            amount_cells = [c for c, cell in enumerate(cells) if is_amount(cell) and _digits(cell)]
            if not amount_cells and not any(real(a) for a in amounts):
                # a text row ending in a bare number ("... un solde de 5,682,582 fr. 28"): the number is its text
                label, amounts = " ".join(_norm(lines[content[k]]) for k in ks), []
                label = RULE.sub("", label)
            # the plain read's amounts, in order, to the grid's amount cells they are
            used = set()
            for amount in amounts:
                best, score = None, MIN_AMOUNT_SIMILARITY
                for c in amount_cells:
                    if c in used:
                        continue
                    similarity = difflib.SequenceMatcher(None, _digits(amount), _digits(cells[c])).ratio()
                    if similarity > score or (similarity == 1.0 and best is None):
                        best, score = c, similarity
                if best is None:
                    missing.append((r, amount))
                    continue
                used.add(best)
                if _digits(amount) != _digits(cells[best]):
                    merged.corrections.append({"row": r, "cell": best, "from": cells[best], "to": amount})
                    cells[best] = amount
            # the label from the plain read, when the grid has it in one cell and reads the same words
            label_cells = [c for c, cell in enumerate(cells) if cell and not is_amount(cell)]
            if label and len(label_cells) == 1 and cells[label_cells[0]] != label \
                    and _similarity(cells[label_cells[0]], label) >= MIN_LABEL_SIMILARITY:
                merged.corrections.append({"row": r, "cell": label_cells[0], "from": cells[label_cells[0]], "to": label})
                cells[label_cells[0]] = label
        merged.rows.append(cells)

    # an amount the grid didn't place may still be a row of its own in the grid: a subtotal printed on the line of
    # the last item, that the grid put on the next row (or an amount-only row just above)
    lost = []
    for r, amount in missing:
        near = [grid[x] for x in (r - 1, r + 1) if 0 <= x < len(grid)]
        if not any(_digits(cell) == _digits(amount) for row in near for cell in row if is_amount(cell)):
            lost.append(amount)
    if lost:
        problems.append(f"{len(lost)} amount(s) of the plain read not in the grid, e.g. {lost[0]!r}")

    # the plain read's rules, between the rows they stand between; only a rule with amounts above and below it (or
    # at the end) is kept, the line under a column heading is not one
    line_row = {}
    for r, ks in enumerate(matched):
        for k in ks:
            line_row[content[k]] = r
    has_amount = [any(is_amount(cell) and _digits(cell) for cell in row) for row in merged.rows]
    merged.rule_above = [False] * len(merged.rows)
    for k, line in enumerate(lines):
        starts_with_rule = bool(RULE.match(_norm(line)))
        if not starts_with_rule:
            continue
        if not rule_only[k] and k in line_row:          # "--- 979,500 »": a rule above that row
            merged.rule_above[line_row[k]] = True
            continue
        after = next((line_row[x] for x in range(k + 1, len(lines)) if x in line_row), None)
        before = next((line_row[x] for x in range(k - 1, -1, -1) if x in line_row), None)
        if after is None:
            merged.rule_below_last = before is not None and has_amount[before]
        elif before is not None and has_amount[before] and has_amount[after]:
            merged.rule_above[after] = True
    return merged
