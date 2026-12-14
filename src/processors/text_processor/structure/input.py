""" Deed input: one OCR JSON per deed (`<record_id>_OCR.json`, one published act of the Moniteur annexes).

    Two formats are read: the OCR JSON described below, and a record folder with `ocr_data.json` (pages of blocks
    {bbox, text, column, label}, in reading order, cropped to the deed) + `record_meta.json` (the record), which
    `from_blocks` turns into the same structure (scan index = the header page `start_header_bbox_page` + page).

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
    year: int | None = None  # the Moniteur year: from the file name `YEAR_…`, else the header's publication date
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


MATH_ONLY = re.compile(r"\s*\$[^$]*\$\s*")  # a block that is only a formula
LINE_COUNT = re.compile(r"(?i)lig")  # `$ \left[=\mathrm{25~lig.}\right] $`: the printer's line count, not text


def from_blocks(path: Path) -> dict:
    """ `<folder>/ocr_data.json` (+ `record_meta.json`) as an OCR JSON: each block an element with an id
        (`p<page>_b<k>`) and its list position as reading order; a block that is only a formula is a Formula. """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    meta_file = path.with_name("record_meta.json")
    record = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    record = {"record_id": data.get("record_id"), "record_title": data.get("record_title"), **record}
    first = record.get("start_header_bbox_page")
    pages = []
    for i, page in enumerate(data.get("pages", [])):
        scan = first + i if isinstance(first, int) else i
        elements = []
        for k, b in enumerate(page.get("blocks", [])):
            text = b.get("text") or ""
            label = b.get("label")
            if label == "Text" and MATH_ONLY.fullmatch(text):
                label = "Line-count" if LINE_COUNT.search(text) else "Formula"
            elements.append({"id": f"p{scan}_b{k}", "label": label, "bbox": b.get("bbox"), "column": b.get("column"),
                             "reading_order": k, "ocr": {"text": text if label not in ("Formula", "Line-count") else ""}})
        pages.append({"page": scan, "scan_index": scan, "elements": elements})
    return {"record": record, "pages": pages, "volume": volume_headers(path.parent.parent)}


_VOLUMES: dict = {}


def volume_headers(volume: Path) -> dict:
    """ {scan page: {"publication": header text, "number": Moniteur page}} from the page headers of every record
        folder of a volume: a folder holds only its own deed's part of a page, so a page's header is often in a
        neighbouring deed's folder. """
    volume = Path(volume)
    if volume not in _VOLUMES:
        out = {}
        for f in volume.glob("*/ocr_data.json"):
            meta = f.with_name("record_meta.json")
            first = json.loads(meta.read_text(encoding="utf-8")).get("start_header_bbox_page") if meta.exists() else None
            if not isinstance(first, int):
                continue
            for i, page in enumerate(json.loads(f.read_text(encoding="utf-8")).get("pages", [])):
                for b in page.get("blocks", []):
                    text = (b.get("text") or "").strip()
                    if b.get("label") != "Page-header":
                        continue
                    if re.fullmatch(r"\d{1,4}", text):
                        out.setdefault(first + i, {}).setdefault("number", int(text))
                    elif PUBLICATION.search(text):
                        out.setdefault(first + i, {}).setdefault("publication", text)
        _VOLUMES[volume] = out
    return _VOLUMES[volume]


def cropped_column(data: dict) -> str | None:
    """ The deed starts in the right column but its blocks were cut at a column split right of the deed header's
        left edge: the first letters of every line are lost (`résent extrait` for `Le présent extrait`). """
    record = data.get("record", {})
    meta, header = record.get("start_header_bbox_meta") or {}, record.get("start_header_bbox")
    if meta.get("side") != "RIGHT" or not header or not data.get("pages"):
        return None
    split = meta.get("halfline")
    texts = [e for e in data["pages"][0]["elements"] if e.get("label") == "Text" and e.get("bbox")]
    if split and texts and min(e["bbox"][0] for e in texts) >= split > header[0] + 60:
        return (f"right column cut at x={split}, right of the deed header (x={header[0]}): the first letters of "
                f"the lines on page {data['pages'][0]['page']} are lost")
    return None


def load(path: Path) -> Deed:
    """ The deed of one OCR JSON (or of `ocr_data.json`, see from_blocks). """
    from src.processors.text_processor.structure.acts import parse_date

    path = Path(path)
    blocks = path.name == "ocr_data.json"
    data = from_blocks(path) if blocks else json.loads(path.read_text(encoding="utf-8"))
    record = data.get("record", {})
    deed = Deed(id=str(record.get("record_id") if record.get("record_id") is not None
                       else path.stem.replace("_OCR", "")),
                deed_number=(str(record.get("internal_record_number") or "").strip(" .") or None),
                title=record.get("record_title"),
                source_file=f"{path.parent.name}/{path.name}" if path.name in ("OCR.json", "ocr_data.json") else path.name)
    crop = cropped_column(data) if blocks else None
    if crop:
        deed.warnings.append(crop)
    headers, numbers, page_numbers = [], [], []
    for page in data.get("pages", []):
        page_numbers.append(None)
        elements = sorted(page.get("elements", []), key=lambda e: e.get("reading_order", 0))
        for k, e in enumerate(elements):
            text = ((e.get("ocr") or {}).get("text") or "").strip()
            if e.get("label") == "Page-header":
                if re.fullmatch(r"\d{1,4}", text):
                    numbers.append(text)
                    page_numbers[-1] = int(text)
                else:
                    headers.append(text)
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
            if deed.header is None and len(deed.pieces) == 1 and (e.get("label") == "Section-header" or (
                    deed.deed_number and re.match(rf"\s*{re.escape(deed.deed_number)}\s*\.", text))):
                deed.header = (deed.pieces[0]["start"], deed.pieces[0]["end"])
        for gap in layout_gaps(page):
            deed.warnings.append(f"possible missing text on page {gap['page']} ({gap['column']} column) between "
                                 f"{gap['after']} and {gap['before']} (~{gap['est_lines']} lines)")
    if deed.header:  # the number printed in the act header wins over the record's (OCR of the same header, or wrong)
        m = re.match(r"\s*(\d{1,4}(?:\s?(?:bis|ter))?)\s*\.\s*[—–-]", deed.text[deed.header[0]:deed.header[1]])
        if m and m.group(1).replace(" ", "") != (deed.deed_number or ""):
            deed.warnings.append(f"deed number {m.group(1)} in the act header, {deed.deed_number} in the record: "
                                 f"the header's is used")
            deed.deed_number = m.group(1).replace(" ", "")
        # the record has no title: the one printed in the act header
        printed = deed.text[deed.header[0] + m.end():deed.header[1]].strip() if m else ""
        if not deed.title and len(printed) >= 10:
            deed.title = printed
    volume = data.get("volume") or {}
    if volume:  # pages of the deed without their own header: the header of the same scan page in the volume
        scans = [p.get("page") for p in data.get("pages", [])]
        for k, scan in enumerate(scans):
            if page_numbers[k] is None and (volume.get(scan) or {}).get("number"):
                page_numbers[k] = volume[scan]["number"]
                numbers.append(str(page_numbers[k]))
        if not any(PUBLICATION.search(h) for h in headers):
            near = [v["publication"] for scan in scans for v in [volume.get(scan) or {}] if v.get("publication")]
            if not near:  # the nearest earlier page with a date (the annexes are in date order)
                earlier = [scan for scan in volume if scans and scan <= scans[0] and volume[scan].get("publication")]
                near = [volume[max(earlier)]["publication"]] if earlier else []
            if near:
                headers.append(near[0])
                deed.warnings.append("publication date taken from the page header in a neighbouring record folder")
    pub = next((PUBLICATION.search(h) for h in headers if PUBLICATION.search(h)), None)
    if pub:
        iso, _ = parse_date(pub.group(1))
        deed.publication = {"text": pub.group(0), "date": iso}
    pages = infer_pages(page_numbers)
    if pages:
        first, last = pages
        deed.publication["pages"] = f"{first}–{last}" if last != first else str(first)
        if numbers and (first != int(numbers[0]) or last != int(numbers[-1])):
            deed.warnings.append("Moniteur page number inferred for a page without a readable number (cropped header)")
    deed.year = year_of(path)
    pub_year = int(deed.publication["date"][:4]) if deed.publication.get("date") else None
    if deed.year is None:
        deed.year = pub_year
        if pub_year:
            deed.warnings.append("year not in the file name (YEAR_…): taken from the page header")
    elif pub_year and pub_year != deed.year:
        deed.warnings.append(f"file name year {deed.year} differs from the page header's {pub_year}")
    return deed


def infer_pages(page_numbers: list[int | None]) -> tuple[int, int] | None:
    """ (first, last) Moniteur page of a deed: one scan is one printed page, so a page whose header number is missing
        (cropped) is numbered from its neighbours (`[None, 171, 172, 173]` -> 170–173). """
    known = [(i, n) for i, n in enumerate(page_numbers) if n is not None]
    if not known:
        return None
    if any(n - i != known[0][1] - known[0][0] for i, n in known):  # not consecutive: keep what is printed
        return known[0][1], known[-1][1]
    offset = known[0][1] - known[0][0]
    return offset, offset + len(page_numbers) - 1


def year_of(path: Path) -> int | None:
    """ The Moniteur year in the file name (`1886_…_….json`), or in the record folder's name for `<folder>/OCR.json`. """
    path = Path(path)
    for name in (path.stem, path.parent.name):
        m = re.match(r"((?:18|19|20)\d{2})_", name)
        if m:
            return int(m.group(1))
    return None


def natural_key(path: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(path))]


def ocr_files(paths: list[Path]) -> list[Path]:
    """ The OCR JSON files of the inputs: files as given; folders searched recursively for `OCR.json` or
        `ocr_data.json` (one folder per record, `<record_id>-<slug>/…`) or `<id>_OCR.json`, without the title pages;
        natural order, each file once. """
    import logging

    found = []
    for path in map(Path, paths):
        if path.is_file():
            found.append(path)
            continue
        hits = [p for p in path.rglob("*.json") if p.name in ("OCR.json", "ocr_data.json")
                or p.name.endswith("_OCR.json")]
        hits = [p for p in hits if not title_pages(p)]
        if not hits:
            logging.getLogger(__name__).warning("no OCR JSON under %s", path)
        found += hits
    return sorted(dict.fromkeys(p.resolve() for p in found), key=natural_key)


def title_pages(path: Path) -> bool:
    """ The folder of the volume's title pages (record 0, `TITLE_PAGES`), not a deed. """
    meta = Path(path).with_name("record_meta.json")
    if Path(path).name != "ocr_data.json" or not meta.exists():
        return False
    return json.loads(meta.read_text(encoding="utf-8")).get("record_title") == "TITLE_PAGES"


def deeds(paths: list[Path]) -> list[Deed]:
    """ The deeds of OCR JSON files or of folders holding them (see ocr_files); the deed id is the record id inside
        the JSON, never the file name. """
    out = [load(f) for f in ocr_files(paths)]
    seen = {}
    for deed in out:  # the Moniteur numbers are unique within a year
        if deed.deed_number:
            seen.setdefault((deed.year, deed.deed_number), []).append(deed)
    for same in (v for v in seen.values() if len(v) > 1):
        for deed in same:
            others = ", ".join(d.id for d in same if d is not deed)
            deed.warnings.append(f"deed number {deed.deed_number} also given to record {others}: one of them is wrong")
    return out


def apply_corrections(deeds: list[Deed], path: Path) -> None:
    """ Deed numbers misprinted in the Moniteur and corrected in its table of contents, from a CSV with the columns
        year, printed_number, number: the deed gets the correct number; the printed one goes into a warning. """
    import csv

    fixes = {(int(r["year"]), r["printed_number"].strip()): r["number"].strip()
             for r in csv.DictReader(open(path, encoding="utf-8"))}
    for deed in deeds:
        right = fixes.get((deed.year, deed.deed_number))
        if right:
            deed.warnings.append(f"deed number printed as {deed.deed_number}, corrected to {right} (table of contents)")
            deed.deed_number = right

