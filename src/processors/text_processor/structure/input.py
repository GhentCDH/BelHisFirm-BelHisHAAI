""" Deeds from OCR text folders: one folder per company deed with its text files (the normal case, unit "deed"), or
    one folder per page (unit "page", the older sample data).

    With a paragraphs.json (layout label of every paragraph, in reading order) page headers and footers are dropped;
    without one, every .txt file of the folder is read in natural order (`page_2.txt` before `page_10.txt`). Paragraphs are joined with a blank line (a hard boundary for the linker), and every
    character offset of the deed text maps back to its folder and paragraph file (evidence).

    unit "deed": the folder is one deed. unit "page": the pages are concatenated in folder order and split into deeds
    at a section header that starts with an act number (`4673. — Buyssens et De Wolf, … — Dissolution.`); text
    before the first header (a deed continued from an earlier page) becomes a deed of its own, marked continued.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DROP = {"Page-header", "Page-footer", "Picture", "Table"}
DEED_START = re.compile(r"^\s*(\d{2,6})\s*\.\s*[—–-]")


@dataclass
class Paragraph:
    text: str
    folder: str
    file: str
    label: str


@dataclass
class Deed:
    id: str
    text: str = ""
    pieces: list = field(default_factory=list)  # (start, end, folder, file, label)
    header: tuple[int, int] | None = None  # offsets of the act header paragraph
    act_number: str | None = None
    continued: bool = False

    def add(self, p: Paragraph) -> None:
        if self.text:
            self.text += "\n\n"
        start = len(self.text)
        self.text += p.text
        self.pieces.append((start, len(self.text), p.folder, p.file, p.label))

    def source(self, start: int) -> tuple[str, str] | None:
        """ (folder, paragraph file) of a character offset. """
        for s, e, folder, file, _ in self.pieces:
            if s <= start < e:
                return folder, file
        return None


def natural(path: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def text_dir(folder: Path) -> Path:
    """ Where a deed folder keeps its text files: its `text_boxes/` subfolder if it has one, else itself. """
    return folder / "text_boxes" if (folder / "text_boxes").is_dir() else folder


def paragraphs(folder: Path) -> list[Paragraph]:
    """ The paragraphs of a folder in reading order: from paragraphs.json ({"paragraphs": [...]}) or index.json (a list
        of boxes), both with a layout label per file; without either, every .txt in natural order. """
    tdir = text_dir(folder)
    for name in ("paragraphs.json", "index.json"):
        if (tdir / name).exists():
            meta = json.loads((tdir / name).read_text(encoding="utf-8"))
            items = meta.get("paragraphs", []) if isinstance(meta, dict) else meta
            out = []
            for item in items:
                path = tdir / item.get("file", "")
                if item.get("label") in DROP or not path.is_file():
                    continue
                text = path.read_text(encoding="utf-8").strip()
                if text:
                    out.append(Paragraph(text, folder.name, path.name, item.get("label", "")))
            return out
    out = []
    for path in sorted(tdir.glob("*.txt"), key=natural):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            out.append(Paragraph(text, folder.name, path.name, ""))
    return out


def folders(root: Path) -> list[Path]:
    """ The text folders under root (root itself if it holds text), in natural name order. """
    has_text = lambda f: any((text_dir(f) / n).exists() for n in ("paragraphs.json", "index.json")) \
        or any(text_dir(f).glob("*.txt"))
    if has_text(root):
        return [root]
    return sorted((p for p in root.iterdir() if p.is_dir() and has_text(p)), key=natural)


def deeds(roots: list[Path], unit: str = "deed") -> list[Deed]:
    out: list[Deed] = []
    if unit == "deed":
        for folder in (f for root in roots for f in folders(root)):
            deed = Deed(id=folder.name)
            for p in paragraphs(folder):
                if deed.header is None and p.label == "Section-header" and (m := DEED_START.match(p.text)):
                    deed.act_number = m.group(1)
                    deed.add(p)
                    deed.header = deed.pieces[-1][:2]
                else:
                    deed.add(p)
            if deed.header is None and (m := DEED_START.match(deed.text)):  # plain text files: the first line
                deed.act_number = m.group(1)
                deed.header = (0, deed.text.find("\n") if "\n" in deed.text else len(deed.text))
            out.append(deed)
        return out
    current: Deed | None = None
    for folder in (f for root in roots for f in folders(root)):
        for p in paragraphs(folder):
            start = DEED_START.match(p.text) if p.label == "Section-header" else None
            if start:
                current = Deed(id=f"act_{start.group(1)}", act_number=start.group(1))
                current.add(p)
                current.header = current.pieces[-1][:2]
                out.append(current)
            else:
                if current is None:
                    current = Deed(id=f"{folder.name}_continued", continued=True)
                    out.append(current)
                current.add(p)
    return out
