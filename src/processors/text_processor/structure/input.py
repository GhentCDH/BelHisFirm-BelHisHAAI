""" Deed input: one OCR JSON per deed (`<record_id>_OCR.json`, one published act of the Moniteur annexes).

    The OCR JSON has the record (record_id, record_title = the act header, internal_record_number = the Moniteur act
    number `343.`), the pages with their layout elements in reading order (label, bbox, column, `ocr.text`, or
    `ocr_skipped` for what was not read, e.g. tables), and a top-level text that still holds the page headers.

    The deed text is the elements in reading order without page headers / footers and unread elements, one element
    per paragraph (a blank line: a hard boundary for the linker), with the hyphenation of line breaks repaired
    (`confor- mément`, `Gom-BERT`). Every character offset maps back to its page, scan, element and bbox (evidence).
    From the page headers: the publication (`ANNEXE AU MONITEUR BELGE DU 20 MARS 1880`, the Moniteur page numbers).
    Warnings: unread elements and bands of a page without any element where text is expected (layout gaps).
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SKIP_LABELS = {"Page-header", "Page-footer", "Picture", "Formula", "Table"}
GAP_FACTOR = 3  # a vertical gap larger than this many single-line heights is a possible missed block
PUBLICATION = re.compile(r"(?i)MONITEUR\s+BELGE\s+DU\s+(.+?)\.?\s*$")


@dataclass
class Deed:
    id: str
    text: str = ""
    pieces: list = field(default_factory=list)  # {start, end, page, scan_index, element, layout, bbox}
    header: tuple[int, int] | None = None  # offsets of the act header (the record's title element)
    deed_number: str | None = None
    title: str | None = None
    source_file: str | None = None
    publication: dict = field(default_factory=dict)  # {text, date, pages}
    warnings: list = field(default_factory=list)
    continued: bool = False

    def add(self, text: str, **where) -> None:
        if self.text:
            self.text += "\n\n"
        start = len(self.text)
        self.text += text
        self.pieces.append({"start": start, "end": len(self.text), **where})

    def source(self, start: int) -> dict | None:
        """ The page, scan, element and bbox of a character offset. """
        for piece in self.pieces:
            if piece["start"] <= start < piece["end"]:
                return {k: v for k, v in piece.items() if k not in ("start", "end")}
        return None


def dehyphenate(text: str) -> str:
    """ Words broken at a line end: `confor- mément` -> `conformément`, `Gom-BERT` -> `GomBERT` (a capitalised word
        continued in capitals: the OCR of a line break in a signature, -> `Gombert`). Real compounds (`Hooreman-Driessen`,
        `Marché-aux-Charbons`) are kept. """
    text = re.sub(r"(\w)-\s+([a-zà-ÿ])", r"\1\2", text)
    return re.sub(r"\b([A-ZÀ-Ý][a-zà-ÿ]+)-([A-ZÀ-Ý]{3,})\b", lambda m: m.group(1) + m.group(2).lower(), text)


def layout_gaps(page: dict) -> list[dict]:
    """ Bands of a page with no element where text is expected (the layout model missed a block, which then never got
        OCR'd): per column (a `single` full-width element counts for both), gaps between the vertical extents of
        consecutive elements larger than GAP_FACTOR single-line heights (median of the lower half of the element
        heights). Every element counts as covered, also unread ones (tables). """
    elements = [e for e in page.get("elements", []) if e.get("bbox") and e.get("label") not in ("Page-header",
                                                                                                "Page-footer")]
    if not elements:
        return []
    heights = sorted(e["bbox"][3] - e["bbox"][1] for e in elements)
    lower = heights[: max(1, len(heights) // 2)]
    line = lower[len(lower) // 2]
    columns = {e.get("column", "single") for e in elements} - {"single"} or {"single"}
    out = []
    for column in sorted(columns):
        col = sorted((e for e in elements if e.get("column", "single") in (column, "single")), key=lambda e: e["bbox"][1])
        bottom, last = None, None
        for e in col:
            y0, y1 = e["bbox"][1], e["bbox"][3]
            if bottom is not None and y0 - bottom > GAP_FACTOR * line:
                out.append({"page": page.get("page"), "column": column, "after": last["id"], "before": e["id"],
                            "y_from": bottom, "y_to": y0, "est_lines": max(1, round((y0 - bottom) / (line * 1.25)))})
            if bottom is None or y1 > bottom:
                bottom, last = y1, e
    return out


def load(path: Path) -> Deed:
    """ The deed of one OCR JSON. """
    from src.processors.text_processor.structure.acts import parse_date

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    record = data.get("record", {})
    deed = Deed(id=str(record.get("record_id") or Path(path).stem.replace("_OCR", "")),
                deed_number=(str(record.get("internal_record_number") or "").strip(" .") or None),
                title=record.get("record_title"),
                source_file=f"{Path(path).parent.name}/{Path(path).name}" if Path(path).name == "OCR.json" else Path(path).name)
    headers, numbers = [], []
    for page in data.get("pages", []):
        elements = sorted(page.get("elements", []), key=lambda e: e.get("reading_order", 0))
        for k, e in enumerate(elements):
            text = ((e.get("ocr") or {}).get("text") or "").strip()
            if e.get("label") == "Page-header":
                (numbers if re.fullmatch(r"\d{1,4}", text) else headers).append(text)
                continue
            if e.get("label") == "Page-footer":
                continue
            if e.get("ocr_skipped") or (not text and e.get("label") in SKIP_LABELS):
                if str(e.get("ocr_skipped", "")).startswith(("table", "picture", "formula")) or \
                        e.get("label") in ("Table", "Picture", "Formula"):
                    before = next((((x.get("ocr") or {}).get("text") or "").strip() for x in reversed(elements[:k])
                                   if ((x.get("ocr") or {}).get("text") or "").strip()
                                   and x.get("label") not in ("Page-header", "Page-footer")), "")
                    deed.warnings.append(f"{e.get('label', 'element').lower()} on page {page.get('page')} not read"
                                         + (f" (after \"{before[:40]}\")" if before else ""))
                continue
            if not text:
                continue
            deed.add(dehyphenate(text), page=page.get("page"), scan_index=page.get("scan_index"), element=e.get("id"),
                     layout=e.get("label"), bbox=e.get("bbox"))
            if deed.header is None and len(deed.pieces) == 1 and deed.deed_number and \
                    re.match(rf"\s*{re.escape(deed.deed_number)}\s*\.", text):
                deed.header = (deed.pieces[0]["start"], deed.pieces[0]["end"])
        for gap in layout_gaps(page):
            deed.warnings.append(f"possible missing text on page {gap['page']} ({gap['column']} column) between "
                                 f"{gap['after']} and {gap['before']} (~{gap['est_lines']} lines)")
    pub = next((PUBLICATION.search(h) for h in headers if PUBLICATION.search(h)), None)
    if pub:
        iso, _ = parse_date(pub.group(1))
        deed.publication = {"text": pub.group(0), "date": iso}
    if numbers:
        deed.publication["pages"] = f"{numbers[0]}–{numbers[-1]}" if len(numbers) > 1 else numbers[0]
    return deed


def natural_key(path: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(path))]


def ocr_files(paths: list[Path]) -> list[Path]:
    """ The OCR JSON files of the inputs: files as given; folders searched recursively for `OCR.json` (one folder per
        record, `<record_id>-<slug>/OCR.json`) or `<id>_OCR.json`; natural order, each file once. """
    import logging

    found = []
    for path in map(Path, paths):
        if path.is_file():
            found.append(path)
            continue
        hits = [p for p in path.rglob("*.json") if p.name == "OCR.json" or p.name.endswith("_OCR.json")]
        if not hits:
            logging.getLogger(__name__).warning("no OCR JSON under %s", path)
        found += hits
    return sorted(dict.fromkeys(p.resolve() for p in found), key=natural_key)


def deeds(paths: list[Path]) -> list[Deed]:
    """ The deeds of OCR JSON files or of folders holding them (see ocr_files); the deed id is the record id inside
        the JSON, never the file name. """
    return [load(f) for f in ocr_files(paths)]
