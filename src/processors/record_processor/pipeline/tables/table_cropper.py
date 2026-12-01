import re
import unicodedata

from PIL import Image


def find_caption_above(table_box, caption_boxes: list, max_gap: int, min_overlap: float):
    """Return the (x0, y0, x1, y1) of the caption box closest above table_box, if any qualifies.

    Ported from BelHisFirm---HisTableFinder's crop_tables.py, except that a caption may now reach into the table by
    up to half its own height (it allowed 5 px, captions here overlap the table box by up to ~10 px).
    """
    tx0, ty0, tx1, _ = table_box
    best = None
    best_gap = None
    for cx0, cy0, cx1, cy1 in caption_boxes:
        overlap = min(tx1, cx1) - max(tx0, cx0)
        if overlap <= 0:
            continue
        min_width = min(tx1 - tx0, cx1 - cx0)
        if min_width <= 0 or overlap / min_width < min_overlap:
            continue
        gap = ty0 - cy1
        if gap < -(cy1 - cy0) / 2 or gap > max_gap:
            continue
        if best_gap is None or gap < best_gap:
            best = (cx0, cy0, cx1, cy1)
            best_gap = gap
    return best


def area(box) -> float:
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def overlap_area(a, b) -> float:
    return max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)


def resolve_overlaps(boxes: list, nested_overlap: float) -> list[list]:
    """ Table BOXES (x0, y0, x1, y1) without overlaps, in their original order:
        - a box with at least NESTED_OVERLAP of its area inside a bigger one is dropped: a duplicate or a part of
          it, whose content the bigger box already holds
        - two boxes that partly overlap are both cut back to the middle of the overlap: left/right when they lie
          side by side (two columns), top/bottom when stacked (whichever overlap is narrower) """

    by_size = sorted(range(len(boxes)), key=lambda i: area(boxes[i]), reverse=True)
    kept = []
    for i in by_size:
        if not any(overlap_area(boxes[i], boxes[k]) >= nested_overlap * area(boxes[i]) for k in kept):
            kept.append(i)
    result = {i: list(boxes[i]) for i in kept}

    for n, i in enumerate(kept):
        for j in kept[n + 1:]:
            a, b = result[i], result[j]
            ix = min(a[2], b[2]) - max(a[0], b[0])
            iy = min(a[3], b[3]) - max(a[1], b[1])
            if ix <= 0 or iy <= 0:
                continue
            if ix <= iy:
                first, second = (a, b) if a[0] <= b[0] else (b, a)
                middle = (max(a[0], b[0]) + min(a[2], b[2])) // 2
                first[2], second[0] = min(first[2], middle), max(second[0], middle)
            else:
                first, second = (a, b) if a[1] <= b[1] else (b, a)
                middle = (max(a[1], b[1]) + min(a[3], b[3])) // 2
                first[3], second[1] = min(first[3], middle), max(second[1], middle)
    return [result[i] for i in sorted(kept)]


def boxes_above(table_box, boxes: list, table_boxes: list, max_gap: float, min_overlap: float) -> list[tuple]:
    """ The (x0, y0, x1, y1) of BOXES before TABLE_BOX, nearest first: above it (up to MAX_GAP pixels), in the same
        column (overlapping it horizontally by MIN_OVERLAP of the narrower one), with no other table of TABLE_BOXES
        in between. Other boxes may lie in between, a section header can introduce a sentence before its table. """

    tx0, ty0, tx1, _ = table_box

    def same_column(box) -> bool:
        overlap = min(tx1, box[2]) - max(tx0, box[0])
        narrower = min(tx1 - tx0, box[2] - box[0])
        return narrower > 0 and overlap / narrower >= min_overlap

    found = []
    for box in boxes:
        gap = ty0 - box[3]
        if gap < -(box[3] - box[1]) / 2 or gap > max_gap or not same_column(box):  # may reach into the table by half its height
            continue
        between = any(same_column(other) and other[1] >= box[3] - 5 and other[3] <= ty0 + 5
                      for other in table_boxes if tuple(other) != tuple(table_box))
        if not between:
            found.append(tuple(box))
    return sorted(found, key=lambda box: -box[3])


def find_header_above(table_box, header_boxes: list, table_boxes: list, max_gap: float, min_overlap: float):
    """ The nearest Section-header before TABLE_BOX (see boxes_above), None if there is none. """

    found = boxes_above(table_box, header_boxes, table_boxes, max_gap, min_overlap)
    return found[0] if found else None


def normalize(text: str) -> str:
    """ TEXT in lower case, without accents and with every run of other characters than letters a single space. """

    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z]+", " ", plain).split())


def looks_like_title(text: str, title_words: list[str], max_words: int) -> bool:
    """ Whether TEXT (a Text box read by GLM-OCR) is a table title: at most MAX_WORDS words, one of TITLE_WORDS among
        them (as whole words), e.g. "ACTIF." or "Compte de profits et pertes au 31 décembre 1911". """

    plain = normalize(text)
    if not plain or len(plain.split()) > max_words:
        return False
    return any(f" {normalize(word)} " in f" {plain} " for word in title_words)


class TableCropper:
    """Builds in-memory table crops from a page image and its detected Table/Caption/Section-header regions (as
    returned by VisionAnalyzer.detect_layout): overlapping table boxes are resolved first (resolve_overlaps), every
    table gets its title (the Caption directly above it, else the nearest Section-header before it, see
    find_header_above; without either the nearest Text boxes above it as candidates, which the transcribe sub-stage
    reads, see looks_like_title), and a crop includes its Caption but never runs into another table."""

    def __init__(self, table_config):
        self.table_config = table_config

    def build_crops(self, image: Image.Image, table_regions: list[dict], caption_regions: list[dict],
                    header_regions: list[dict] | None = None, text_regions: list[dict] | None = None) -> list[dict]:
        """Returns [{"bbox": [x0, y0, x1, y1], "image": PIL.Image crop, "title": {"label", "bbox"} | None,
        "title_image": PIL.Image crop | None, "title_candidates": [{"bbox", "image"}, ...], "heading_candidates":
        [{"bbox", "image"}, ...]}, ...], one per table left after resolving overlaps. Title candidates (Text boxes) only
        for a table without Caption or Section-header. Heading candidates are the nearest Section-headers above a table
        (other tables may lie in between: a Passif's "Bilan au ..." is above its Actif), read by the transcribe
        sub-stage for the statement heading with its date or year."""
        config = self.table_config
        caption_boxes = [tuple(r["bbox"]) for r in caption_regions]
        header_boxes = [tuple(r["bbox"]) for r in header_regions or []]
        text_boxes = [tuple(r["bbox"]) for r in text_regions or []]
        table_boxes = resolve_overlaps([r["bbox"] for r in table_regions], config.nested_overlap)

        crops = []
        for table_box in table_boxes:
            title, candidates = None, []
            caption_box = find_caption_above(table_box, caption_boxes, config.caption_max_gap, config.caption_min_overlap)
            if caption_box is not None:
                title = {"label": config.caption_class_name, "bbox": [int(c) for c in caption_box]}
            else:
                header_box = find_header_above(table_box, header_boxes, table_boxes,
                                               config.title_max_gap * image.height, config.caption_min_overlap)
                if header_box is not None:
                    title = {"label": config.header_class_name, "bbox": [int(c) for c in header_box]}
                else:
                    near = boxes_above(table_box, text_boxes, table_boxes, config.title_max_gap * image.height,
                                       config.caption_min_overlap)[:config.title_text_candidates]
                    candidates = [{"bbox": [int(c) for c in box], "image": image.crop(box)} for box in near]

            x0, y0, x1, y1 = table_box
            if caption_box is not None:
                cx0, cy0, cx1, cy1 = caption_box
                x0, y0 = min(x0, cx0), min(y0, cy0)
                x1, y1 = max(x1, cx1), max(y1, cy1)

            margin = config.crop_margin
            x0 = max(0, x0 - margin)
            y0 = max(0, y0 - margin)
            x1 = min(image.width, x1 + margin)
            y1 = min(image.height, y1 + margin)

            # What the caption and margin added stops at the other tables
            for other in table_boxes:
                if other is table_box or overlap_area((x0, y0, x1, y1), other) == 0:
                    continue
                if other[3] <= table_box[1]:
                    y0 = max(y0, other[3])
                elif other[1] >= table_box[3]:
                    y1 = min(y1, other[1])
                elif other[2] <= table_box[0]:
                    x0 = max(x0, other[2])
                elif other[0] >= table_box[2]:
                    x1 = min(x1, other[0])
            if x1 <= x0 or y1 <= y0:
                continue

            headings = boxes_above(table_box, header_boxes, [], config.heading_max_gap * image.height,
                                   config.caption_min_overlap)[:config.heading_candidates]
            crops.append({"bbox": [int(x0), int(y0), int(x1), int(y1)], "image": image.crop((x0, y0, x1, y1)), "title": title,
                          "title_image": image.crop(tuple(title["bbox"])) if title else None, "title_candidates": candidates,
                          "heading_candidates": [{"bbox": [int(c) for c in box], "image": image.crop(box)} for box in headings]})
        return crops
