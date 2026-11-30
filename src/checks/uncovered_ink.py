"""Flag scanned pages where the YOLO layout model missed text: measure the ink that lies outside every predicted box.

Classical, no training. Per page: binarize ink (adaptive threshold) -> drop scan edges and long thin rules ->
heat: the share of ink around every pixel (see ink_heat) -> the hot bands are the text lines -> a line is missed
when most of its ink lies outside the predicted boxes (so a line a box only touches still counts, the descenders
of a box's own last line don't) -> missed lines are joined into blocks, the candidates -> score them by their ink.
Paper texture and bleed-through give lots of ink pixels, but never dense enough to get hot; separator rules do
get hot but are thin (see stroke_height). Every candidate also gets a box (`fix`) that could be added as a region:
the ink of the missed lines (see ink_bounds) with its sides on the column edges most predicted boxes share and its
top and bottom against the boxes above and below (see snap_box).

correct_boxes is the other flow: instead of new boxes it extends the predicted boxes with the text that probably
belongs to them, lines a box cuts through or that stick out of it, and single missed lines right against a box.
Run analyse on the corrected boxes afterwards for what is still missed.
All sizes are fractions of the working image (the page is rescaled to --work-width first), so any scan size works.

Predictions: one YOLO .txt per image (same stem), lines `class xc yc w h` or `class conf xc yc w h`, normalized (only the last four columns are used).
Use --pred-format ultralytics-json / coco-json if you have a single JSON file instead.

Outputs in --out: results.csv, overlays/<page>.png for flagged pages (all pages with --debug-all),
and with --labels also pr_curve.png.

Usage:
    python -m src.checks.uncovered_ink --images datasets/Staatsblad_preanno_1/images \\
        --preds datasets/Staatsblad_preanno_1/labels --out output/uncovered_ink --sample 5

Extending the ignore mask (non-text that would otherwise look like missed ink): add another boolean mask in
`ignore_mask` and OR it in, e.g. a halftone/picture mask from a large closing, a fixed header band, or a mask
from your own non-text classes (Picture, Table) by treating those predicted boxes as covered, which already works.
"""

import argparse
import json
import math
from collections import Counter
import random

from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass
class Config:
    work_width: int = 1400              # pages are rescaled to this width; everything below is relative to it
    margin: float = 0.05                # outer margin ignored (scan edges), fraction of each side
    thresh_block: float = 0.03          # adaptive threshold window, fraction of width
    thresh_c: int = 12                  # adaptive threshold offset: larger = less noise, fainter ink lost
    clahe_clip: float = 2.0             # CLAHE contrast limit before thresholding, 0 = off (faint print gains, noise too)
    clahe_tile: int = 8                 # CLAHE grid: tile_grid x tile_grid regions
    rule_len: float = 0.12              # min length of a ruled line, fraction of width/height
    rule_thick: float = 0.004           # lines up to this thickness (fraction of width) are rules; ink is ignored there
    heat_x: float = 0.03                # width of the window heat is measured in, fraction of width (a few words)
    heat_y: float = 0.004               # height of that window, fraction of width (less than a line)
    heat_min: float = 0.3               # text: at least this share of ink in the window (text lines 0.4-0.65, paper noise up to ~0.15); 0.2-0.35 gave the same areas on test pages
    line_outside: float = 0.5           # a line is missed when at least this share of its ink lies outside the predicted boxes
    block_gap: float = 0.012            # missed lines at most this far apart (fraction of width) are one block
    min_ink: float = 0.0002             # components with less ink than this fraction of the page are specks
    min_stroke: float = 0.0043          # components whose ink columns are lower than this (median, fraction of width) are rules or bleed-through: ~6 px at 1400, text lines 8+, rules 2-5
    min_width: float = 0.04             # components narrower than this fraction of width are stray marks
    min_paper: int = 120                # gray level the background of an area (its pixels without ink) needs: text is printed on paper (~200), a book cover or a dark picture is ~50
    max_line_height: float = 0.03       # height per text line (fraction of width) above which an area is texture, not text (a book cover, a picture): lines are ~0.015, big headings ~0.02
    min_component_frac: float = 0.004   # flag if largest component's ink / page area >= this
    min_total_frac: float = 0.012       # flag if total uncovered ink / page area >= this
    snap_tol: float = 0.02              # fixed box: predicted box edges this close (fraction of width) are one column edge
    neighbour_gap: float = 0.025        # fixed box: top/bottom move to the predicted box above/below when it is this close, fraction of width (~1.5 lines)
    attach_gap: float = 0.01            # correction: a single missed line this close to a box (fraction of width, ~half a line) belongs to it
    attach_min_ink: float = 0.00005     # correction: a line has to stick out of its box with at least this much ink (fraction of the page), less is descenders
    attach_indent: float = 0.03         # correction: a single line only belongs to a box when it starts at most this far (fraction of width) from the box's left edge, not a centered heading


def load_boxes(pred_path: Path, w: int, h: int) -> np.ndarray:
    """ Pixel xyxy boxes (n, 4) from a YOLO .txt file; empty array when there is none. """

    if not pred_path.exists():
        return np.zeros((0, 4))
    rows = [list(map(float, ln.split())) for ln in pred_path.read_text().splitlines() if ln.strip()]
    boxes = [(r[-4], r[-3], r[-2], r[-1]) for r in rows]  # xc yc w h are always the last four columns
    return xywhn_to_xyxy(boxes, w, h)


def xywhn_to_xyxy(boxes, w: int, h: int) -> np.ndarray:
    b = np.array(boxes, dtype=float).reshape(-1, 4)
    return np.stack([(b[:, 0] - b[:, 2] / 2) * w, (b[:, 1] - b[:, 3] / 2) * h,
                     (b[:, 0] + b[:, 2] / 2) * w, (b[:, 1] + b[:, 3] / 2) * h], axis=1)


def load_json_boxes(path: Path, fmt: str) -> dict[str, list]:
    """ stem -> list of pixel xyxy boxes, from an Ultralytics results JSON or a COCO JSON (xywh pixels). """

    data = json.loads(path.read_text())
    out: dict[str, list] = {}
    if fmt == "coco-json":
        names = {im["id"]: Path(im["file_name"]).stem for im in data["images"]}
        for a in data["annotations"]:
            x, y, bw, bh = a["bbox"]
            out.setdefault(names[a["image_id"]], []).append([x, y, x + bw, y + bh])
    else:  # ultralytics-json (model.predict(...).tojson()): [{"name", "box": {x1,y1,x2,y2}}], image name in "image"/"file"
        for d in data:
            b = d["box"]
            out.setdefault(Path(d.get("image", d.get("file", ""))).stem, []).append([b["x1"], b["y1"], b["x2"], b["y2"]])
    return out


def binarize(gray: np.ndarray, cfg: Config) -> np.ndarray:
    """ Ink = darker than its local neighbourhood; copes with uneven, yellowed paper. """

    block = int(cfg.thresh_block * gray.shape[1]) | 1
    if cfg.clahe_clip > 0:
        gray = cv2.createCLAHE(cfg.clahe_clip, (cfg.clahe_tile, cfg.clahe_tile)).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, cfg.thresh_c)


def ignore_mask(ink: np.ndarray, cfg: Config) -> np.ndarray:
    """ Non-text: the outer margin plus long thin horizontal/vertical rules (page border, separators). """

    h, w = ink.shape
    mask = np.zeros_like(ink)
    m = int(cfg.margin * min(h, w))
    mask[:m], mask[-m:], mask[:, :m], mask[:, -m:] = 255, 255, 255, 255
    for kernel in ((int(cfg.rule_len * w), 1), (1, int(cfg.rule_len * h))):
        # opening with a long 1-px kernel keeps only ink runs at least that long, i.e. rules
        lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
        mask |= lines
    # rules are blurred/thicker than their core: grow the mask a little so rule edges don't survive as ink
    t = max(3, int(cfg.rule_thick * w))
    return cv2.dilate(mask, np.ones((t, t), np.uint8))


def box_rects(boxes: np.ndarray, w: int, h: int) -> list[tuple]:
    """ Predicted boxes clipped to the image, as half-open integer (x1, y1, x2, y2). """

    return [(max(int(x1), 0), max(int(y1), 0), min(int(x2) + 1, w), min(int(y2) + 1, h)) for x1, y1, x2, y2 in boxes]


def covered_mask(shape: tuple, rects: list[tuple]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for x1, y1, x2, y2 in rects:
        mask[y1:y2, x1:x2] = 255
    return mask


def free_rect(mask: np.ndarray, region: tuple, ink: np.ndarray, rects: list[tuple]) -> tuple | None:
    """ One rectangle around the MASK pixels inside REGION that intersects none of the RECTS: as long as it hits a
        box, it is cut to the side of that box (above, below, left or right) that keeps the most INK of the mask,
        then tightened to the mask. None when no mask pixels are left. """

    x0, y0, x1, y1 = region
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if len(xs) == 0:
        return None
    x0, y0, x1, y1 = x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1
    hit = next((r for r in rects if overlap(r, (x0, y0, x1, y1))), None)
    if hit is None:
        return int(x0), int(y0), int(x1), int(y1)
    bx1, by1, bx2, by2 = hit
    sides = [(x0, y0, x1, by1), (x0, by2, x1, y1), (x0, y0, bx1, y1), (bx2, y0, x1, y1)]
    sides = [r for r in sides if r[2] > r[0] and r[3] > r[1]]
    kept = lambda r: np.count_nonzero(ink[r[1]:r[3], r[0]:r[2]] & mask[r[1]:r[3], r[0]:r[2]])
    best = max(sides, key=kept, default=None)
    return free_rect(mask, best, ink, rects) if best is not None and kept(best) else None


def ink_heat(ink: np.ndarray, cfg: Config) -> np.ndarray:
    """ Share of ink pixels in a heat_x by heat_y window around every pixel. The window is wide and flat, so a text
        line is one hot band and scattered specks stay cold. """

    w = ink.shape[1]
    return cv2.blur(ink.astype(np.float32) / 255, heat_kernel(w, cfg))


def heat_kernel(w: int, cfg: Config) -> tuple[int, int]:
    return int(cfg.heat_x * w) | 1, int(cfg.heat_y * w) | 1


def missed_lines(ink: np.ndarray, heat: np.ndarray, covered: np.ndarray, cfg: Config) -> np.ndarray:
    """ Mask of the hot bands (text lines) with at least line_outside of their INK outside the COVERED mask. """

    hot = (heat >= cfg.heat_min).astype(np.uint8)
    n, labels = cv2.connectedComponents(hot, connectivity=8)
    total = np.bincount(labels[ink > 0], minlength=n)
    inside = np.bincount(labels[(ink > 0) & (covered > 0)], minlength=n)
    missed = (total - inside) >= cfg.line_outside * np.maximum(total, 1)
    missed[0] = False
    return missed[labels].astype(np.uint8) * 255


def paper_level(gray: np.ndarray, ink: np.ndarray, rect: tuple) -> float:
    """ Median gray level of the pixels without INK in RECT: the paper the text is printed on, or a cover or picture. """

    x1, y1, x2, y2 = rect
    background = gray[y1:y2, x1:x2][ink[y1:y2, x1:x2] == 0]
    return float(np.median(background)) if background.size else 0.0


def stroke_height(residual: np.ndarray, rect: tuple) -> float:
    """ Median number of ink pixels in the columns of RECT that have ink: a text line has the height of its
        letters, a rule or a row of bleed-through specks only a few pixels. """

    x1, y1, x2, y2 = rect
    columns = np.count_nonzero(residual[y1:y2, x1:x2], axis=0)
    return float(np.median(columns[columns > 0])) if columns.any() else 0.0


def edge_clusters(values: list[float], tol: float) -> list[tuple[float, int]]:
    """ (median, size) of every group of VALUES that lie within TOL of their neighbour, for groups of at least two
        boxes. A box edge that no other box shares is an outlier, not a column edge. """

    groups = []
    for value in sorted(values):
        if groups and value - groups[-1][-1] <= tol:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [(float(np.median(group)), len(group)) for group in groups if len(group) >= 2]


def ink_bounds(free_ink: np.ndarray, rect: tuple, rects: list[tuple], cfg: Config) -> tuple:
    """ RECT (a hot area) grown to the ink around it in FREE_INK (the ink outside every box), a side that would then
        hit one of the RECTS stays where it is:
        - left and right to the ink within half a heat window, the heat fades out over that much at the ends of a line
        - top and bottom row by row, while a row has ink over at least 1% of the width, at most half of block_gap:
          the heat leaves out the thin tops and tails of letters (ascenders, descenders, accents) """

    h, w = free_ink.shape
    x1, y1, x2, y2 = rect
    grow = int(cfg.heat_x * w) // 2
    xs = np.nonzero(free_ink[y1:y2, max(x1 - grow, 0):min(x2 + grow, w)].any(axis=0))[0] + max(x1 - grow, 0)
    left, right = (min(xs.min(), x1), max(xs.max() + 1, x2)) if len(xs) else (x1, x2)
    if any(overlap((left, y1, x2, y2), r) for r in rects):
        left = x1
    if any(overlap((left, y1, right, y2), r) for r in rects):
        right = x2

    reach, min_row = int(cfg.block_gap * w) // 2, max(1, (right - left) // 100)
    top, bottom = y1, y2
    while top > max(y1 - reach, 0) and np.count_nonzero(free_ink[top - 1, left:right]) >= min_row:
        top -= 1
    while bottom < min(y2 + reach, h) and np.count_nonzero(free_ink[bottom, left:right]) >= min_row:
        bottom += 1
    if any(overlap((left, top, right, y2), r) for r in rects):
        top = y1
    if any(overlap((left, top, right, bottom), r) for r in rects):
        bottom = y2
    return int(left), int(top), int(right), int(bottom)


def snap_box(rect: tuple, boxes: np.ndarray, page_width: int, cfg: Config) -> tuple:
    """ RECT (x1, y1, x2, y2) with both sides moved to the column edge most predicted BOXES share: the boxes in the
        same column (overlapping RECT horizontally by half of the smaller width), their left edges in the left half
        of RECT for the left side, their right edges in the right half for the right side (so a line across two
        columns doesn't get the other column's edge). Most boxes wins, the nearest edge on a tie. A side stays at
        the ink when no edge is left: edges that cut more than snap_tol into the ink don't count (an index column
        has no shared right edge, only short entries ending together), nor do edges that would make the box overlap
        a predicted box (missed text next to a box on the same rows).
        Top and bottom move to the bottom/top of the nearest predicted box above/below, when within neighbour_gap. """

    left, top, right, bottom = rect
    tol = cfg.snap_tol * page_width
    middle = (left + right) / 2
    column = [b for b in boxes if min(b[2], right) - max(b[0], left) > 0.5 * min(b[2] - b[0], right - left)]

    def most_shared(edges: list[tuple[float, int]], value: float) -> float:
        return max(edges, key=lambda edge: (edge[1], -abs(edge[0] - value)))[0] if edges else value

    def overlaps(x1: float, x2: float) -> bool:
        return any(overlap((x1, top, x2, bottom), box) for box in boxes)

    snapped_left = most_shared([e for e in edge_clusters([b[0] for b in column], tol) if e[0] <= min(left + tol, middle)], left)
    snapped_right = most_shared([e for e in edge_clusters([b[2] for b in column], tol) if e[0] >= max(right - tol, middle)], right)
    if not overlaps(snapped_left, right):
        left = snapped_left
    if not overlaps(left, snapped_right):
        right = snapped_right

    # Top and bottom up to the nearest predicted boxes above and below (the heat misses ascenders, descenders and
    # faint lines at the edges of a block); taking the nearest one keeps the box clear of every other box
    gap = cfg.neighbour_gap * page_width
    beside = [b for b in boxes if min(b[2], right) > max(b[0], left)]
    above = max((b[3] for b in beside if b[3] <= top), default=None)
    below = min((b[1] for b in beside if b[1] >= bottom), default=None)
    if above is not None and top - above <= gap:
        top = above
    if below is not None and below - bottom <= gap:
        bottom = below
    return math.ceil(left), math.ceil(top), math.floor(right), math.floor(bottom)  # inwards: touching a box, never overlapping it


def overlap(a, b) -> bool:
    """ Whether boxes A and B (x1, y1, x2, y2) share any area. """

    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def merge_overlapping(comps: list[dict], residual: np.ndarray, boxes: np.ndarray) -> list[dict]:
    """ COMPS whose fixed boxes overlap merged into one (separate areas can be snapped to the same column edges),
        unless the merged box would overlap one of the predicted BOXES. """

    comps = list(comps)
    merged = True
    while merged:
        merged = False
        for i, j in ((i, j) for i in range(len(comps)) for j in range(i + 1, len(comps))):
            a, b = comps[i]["fix"], comps[j]["fix"]
            fix = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
            if overlap(a, b) and not any(overlap(fix, box) for box in boxes):
                (ax, ay, aw, ah), (bx, by, bw, bh) = comps[i]["bbox"], comps[j]["bbox"]
                x, y = min(ax, bx), min(ay, by)
                bbox = (x, y, max(ax + aw, bx + bw) - x, max(ay + ah, by + bh) - y)
                comps[i] = dict(bbox=bbox, area=bbox[2] * bbox[3], ink=comps[i]["ink"] + comps[j]["ink"], fix=fix,
                                lines=count_lines(residual, bbox), frac=comps[i]["frac"] + comps[j]["frac"])
                del comps[j]
                merged = True
                break
    return comps


def count_lines(residual: np.ndarray, box: tuple) -> int:
    """ Text lines in a component: runs of rows whose ink exceeds a quarter of the median non-empty row. """

    x, y, w, h = box
    rows = residual[y:y + h, x:x + w].sum(axis=1) / 255.0
    active = rows > 0.25 * max(np.median(rows[rows > 0]) if (rows > 0).any() else 0, 1)
    return int(np.sum(active[1:] & ~active[:-1]) + active[0])


def prepare(img: np.ndarray, scale: float, cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ The page (BGR) at working scale: gray, its ink without scan edges, rules and specks, and the ink's heat. """

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = binarize(gray, cfg)
    ink = ink & ~ignore_mask(ink, cfg)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # specks
    return gray, ink, ink_heat(ink, cfg)


def trim_extension(box, rect, others: list) -> tuple | None:
    """ BOX grown to include RECT, cut back where the growth runs into one of the OTHERS boxes it didn't overlap yet
        (the extended side stops at that box). None when that leaves nothing of RECT or still overlaps. """

    bx1, by1, bx2, by2 = box
    x1, y1, x2, y2 = min(bx1, rect[0]), min(by1, rect[1]), max(bx2, rect[2]), max(by2, rect[3])
    for ox1, oy1, ox2, oy2 in (o for o in others if not overlap(box, o) and overlap((x1, y1, x2, y2), o)):
        if oy1 >= by2:
            y2 = min(y2, oy1)
        elif oy2 <= by1:
            y1 = max(y1, oy2)
        elif ox1 >= bx2:
            x2 = min(x2, ox1)
        elif ox2 <= bx1:
            x1 = max(x1, ox2)
    extended = (x1, y1, x2, y2)
    if extended == tuple(box) or not overlap(extended, rect) or any(overlap(extended, o) and not overlap(box, o) for o in others):
        return None
    return extended


def correct_boxes(img: np.ndarray, boxes_px: np.ndarray, scale: float, cfg: Config) -> tuple[np.ndarray, dict[int, list[str]]]:
    """ The predicted boxes (original pixels) extended with the text lines that probably belong to them, and for every
        box that changed (by index) why: one reason per line it took. A line (hot band) belongs to a box when
        - the box cuts through it or it sticks out of the box: the box holding most of its ink gets it, as long as at
          least attach_min_ink sticks out (less is a box's own descenders), or
        - it is missed and alone (no other missed line within block_gap) and lies within attach_gap above or below
          a box that overlaps it horizontally by half its width and whose left edge is within attach_indent of the
          line's start (so not a centered heading): the box above if there is one (a line after a box
          belongs to it, like an index entry's next line), else the one below.
        Only ink tall enough to be text counts (min_stroke, so no rules), no higher than one line and on paper
        (max_line_height, min_paper, so no texture). An extension stops at boxes the box didn't
        overlap yet (see trim_extension). Lines are matched to the original boxes, so they don't chain. """

    gray, ink, heat = prepare(img, scale, cfg)
    h, w = ink.shape
    boxes = boxes_px * scale
    rects = box_rects(boxes, w, h)
    covered = covered_mask(ink.shape, rects)
    kx, ky = heat_kernel(w, cfg)

    n, labels, stats, _ = cv2.connectedComponentsWithStats((heat >= cfg.heat_min).astype(np.uint8), connectivity=8)
    total = np.bincount(labels[ink > 0], minlength=n)
    inside = np.bincount(labels[(ink > 0) & (covered > 0)], minlength=n)
    missed = (total - inside) >= cfg.line_outside * np.maximum(total, 1)
    missed[0] = False
    gap = np.ones((max(int(cfg.block_gap * w), 1), 1), np.uint8)
    missed_px = missed[labels]
    blocks = cv2.connectedComponents(cv2.morphologyEx(missed_px.astype(np.uint8), cv2.MORPH_CLOSE, gap))[1]
    pairs = np.unique(np.stack([blocks[missed_px], labels[missed_px]], axis=1), axis=0)  # (block, line) per missed line
    alone = np.zeros(n, bool)
    alone[pairs[:, 1]] = np.bincount(pairs[:, 0])[pairs[:, 0]] == 1

    corrected = boxes.copy()
    changed: dict[int, list[str]] = {}
    for i in range(1, n):
        if total[i] - inside[i] < cfg.attach_min_ink * w * h:
            continue
        # the line's ink, also where its heat fades out at the ends
        x, y, bw, bh = stats[i][:4]
        x1, y1, x2, y2 = max(x - kx // 2, 0), max(y - ky // 2, 0), min(x + bw + kx // 2, w), min(y + bh + ky // 2, h)
        line = ink[y1:y2, x1:x2] & cv2.dilate((labels[y1:y2, x1:x2] == i).astype(np.uint8) * 255, np.ones((ky, kx), np.uint8))
        outside = line & ~covered[y1:y2, x1:x2]
        if stroke_height(outside, (0, 0, x2 - x1, y2 - y1)) < cfg.min_stroke * w:
            continue
        ys, xs = np.nonzero(line)
        line_rect = (x1 + xs.min(), y1 + ys.min(), x1 + xs.max() + 1, y1 + ys.max() + 1)
        if line_rect[3] - line_rect[1] > cfg.max_line_height * w or paper_level(gray, ink, line_rect) < cfg.min_paper:
            continue  # not one text line on paper but texture

        if inside[i]:
            reason = "a line it cuts through" if inside[i] < total[i] - inside[i] else "a line sticking out of it"
            owner = max(range(len(rects)), key=lambda b: np.count_nonzero(line[max(rects[b][1] - y1, 0):max(rects[b][3] - y1, 0),
                                                                                  max(rects[b][0] - x1, 0):max(rects[b][2] - x1, 0)]))
        elif alone[i]:
            lx1, ly1, lx2, ly2 = line_rect
            # vertical gap to the box, negative when the line's ascenders/descenders reach into it
            near = [(max(ly1 - b[3], b[1] - ly2), b_index) for b_index, b in enumerate(boxes)
                    if min(b[2], lx2) - max(b[0], lx1) >= 0.5 * (lx2 - lx1) and abs(lx1 - b[0]) <= cfg.attach_indent * w]
            # the box above first: a line after a box (an index entry's next line, a paragraph's last) belongs to it
            near = [(boxes[b_index][3] > ly1, gap_to_box, b_index) for gap_to_box, b_index in near if gap_to_box <= cfg.attach_gap * w]
            if not near:
                continue
            above, _, owner = min(near)
            reason = "the single missed line " + ("below it" if not above else "above it")
        else:
            continue

        extended = trim_extension(corrected[owner], line_rect, [other for index, other in enumerate(corrected) if index != owner])
        if extended is None:
            continue
        corrected[owner] = extended
        changed.setdefault(owner, []).append(reason)
    return corrected / scale, changed


def fix_regions(img: np.ndarray, regions: list[dict], cfg: Config, correct: bool = True, missing: bool = True) -> tuple[list[dict], dict]:
    """ Layout REGIONS of the page IMG (BGR) as the pipeline keeps them (dicts with 'bbox' in original pixels,
        'label' and 'confidence') with the two flows applied, used by VisionAnalyzer.detect_layout and by
        yolo_training/visualize.py, so both get the same boxes:
        - CORRECT: boxes extended with the text that belongs to them (correct_boxes), marked 'corrected': True,
          with their 'original_bbox' and the 'correction' reasons
        - MISSING: a new 'Text' region (confidence 0.0, 'missed': True, its 'ink' share and 'lines') for every
          area of text still outside all boxes (analyse, on the corrected boxes)
        Returns the new list (the input is not changed) and the analyse result. describe_fixes puts it in words. """

    scale = cfg.work_width / img.shape[1]
    regions = [dict(region) for region in regions]
    boxes = np.array([region["bbox"] for region in regions], dtype=float).reshape(-1, 4)
    if correct:
        boxes, changed = correct_boxes(img, boxes, scale, cfg)
        for index, reasons in changed.items():
            regions[index]["original_bbox"] = regions[index]["bbox"]
            regions[index]["bbox"] = [int(round(value)) for value in boxes[index]]
            regions[index]["corrected"] = True
            regions[index]["correction"] = reasons
    ink = analyse(img, boxes, scale, cfg)
    if missing:
        for comp in ink["comps"]:
            x1, y1, x2, y2 = (value / scale for value in comp["fix"])
            bbox = [math.ceil(x1), math.ceil(y1), math.floor(x2), math.floor(y2)]  # inwards: it may touch a box, not overlap it
            regions.append({"bbox": bbox, "label": "Text", "confidence": 0.0,
                            "missed": True, "ink": round(comp["frac"], 5), "lines": comp["lines"]})
    return regions, ink


def describe_fixes(regions: list[dict]) -> list[str]:
    """ One line per fix fix_regions made in REGIONS, for the logs: which box was extended (from what to what, with
        what) and which Text regions were added for missed text. Empty when nothing was fixed. """

    lines = []
    for region in regions:
        if region.get("corrected"):
            reasons = Counter(region["correction"])
            taken = ", ".join(reason if count == 1 else f"{reason} (x{count})" for reason, count in reasons.items())
            lines.append(f"extended {region['label']} box {region['original_bbox']} -> {region['bbox']} with {taken}")
    for region in regions:
        if region.get("missed"):
            lines.append(f"added Text region {region['bbox']} for missed text (~{region['lines']} line(s), "
                         f"{region['ink'] * 100:.2f}% of the page in ink)")
    return lines


def analyse(img: np.ndarray, boxes_px: np.ndarray, scale: float, cfg: Config) -> dict:
    """ boxes_px are in the original image's pixels; returns the scores, components and masks (working scale). """

    gray, ink, heat = prepare(img, scale, cfg)
    h, w = gray.shape
    boxes = boxes_px * scale
    rects = box_rects(boxes, w, h)
    covered = covered_mask(ink.shape, rects)

    missed = missed_lines(ink, heat, covered, cfg)
    kx, ky = heat_kernel(w, cfg)
    residual = ink & ~covered & cv2.dilate(missed, np.ones((ky, kx), np.uint8))  # the ink of the missed lines, also where they fade out
    heat[covered > 0] = 0
    gap = np.ones((max(int(cfg.block_gap * w), 1), 1), np.uint8)
    blocks = cv2.morphologyEx(missed, cv2.MORPH_CLOSE, gap) & ~covered  # lines of a block into one area, never into a box
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blocks, connectivity=8)

    comps = []
    for i in range(1, n):
        x, y, bw, bh = stats[i][:4]
        mask = (labels == i).astype(np.uint8)
        rect = free_rect(mask, (x, y, x + bw, y + bh), residual, rects)
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        bw, bh = x2 - x1, y2 - y1
        ink_px = int(np.count_nonzero(residual[y1:y2, x1:x2]))
        if ink_px < cfg.min_ink * w * h or bw < cfg.min_width * w or stroke_height(residual, rect) < cfg.min_stroke * w:
            continue
        if bh / max(count_lines(residual, (x1, y1, bw, bh)), 1) > cfg.max_line_height * w or paper_level(gray, ink, rect) < cfg.min_paper:
            continue  # texture, not text: no line structure, or not on paper
        fix = snap_box(ink_bounds(ink & ~covered, rect, rects, cfg), boxes, w, cfg)
        comps.append(dict(bbox=(x1, y1, bw, bh), area=bw * bh, ink=ink_px, fix=fix,
                          lines=count_lines(residual, (x1, y1, bw, bh)), frac=ink_px / (w * h)))
    comps = merge_overlapping(comps, residual, boxes)
    total = sum(c["ink"] for c in comps) / (w * h)
    top = max((c["frac"] for c in comps), default=0.0)
    return dict(comps=comps, total=total, top=top, boxes=boxes, rects=rects, size=(w, h), gray=gray, residual=residual, heat=heat)


def is_flagged(total: float, top: float, cfg: Config) -> bool:
    return top >= cfg.min_component_frac or total >= cfg.min_total_frac


def save_overlay(res: dict, path: Path, flagged: bool) -> None:
    img = cv2.cvtColor(res["gray"], cv2.COLOR_GRAY2BGR)
    tint = np.zeros_like(img)
    tint[res["residual"] > 0] = (0, 0, 255)
    img = cv2.addWeighted(img, 1, tint, 0.6, 0)  # uncovered ink in red
    for x1, y1, x2, y2 in res["boxes"].astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 140, 0), 2)  # predicted boxes: blue (BGR)
    for c in res["comps"]:
        x, y, x2, y2 = c["fix"]
        cv2.rectangle(img, (x, y), (x2, y2), (0, 0, 255), 3)
        cv2.putText(img, f"{c['frac']*100:.2f}% ~{c['lines']} lines", (x, max(y - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    banner = f"{'FLAGGED' if flagged else 'ok'}  max={res['top']*100:.2f}%  total={res['total']*100:.2f}%"
    cv2.putText(img, banner, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255) if flagged else (0, 140, 0), 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def evaluate(df: pd.DataFrame, labels_csv: Path, cfg: Config, out: Path) -> None:
    """ Precision/recall at the current thresholds, then a sweep that scales both thresholds together. """

    lab = pd.read_csv(labels_csv)[["filename", "missed"]]
    d = df.merge(lab, on="filename")
    if d.empty:
        print("No filenames in --labels match the processed pages.")
        return

    def pr(factor: float):
        flag = (d.max_component_frac >= cfg.min_component_frac * factor) | (d.total_uncovered_frac >= cfg.min_total_frac * factor)
        tp = int((flag & (d.missed == 1)).sum())
        return tp / max(int(flag.sum()), 1), tp / max(int((d.missed == 1).sum()), 1), int(flag.sum())

    p, r, nf = pr(1.0)
    print(f"\nAt current thresholds ({len(d)} labelled pages): precision={p:.2f} recall={r:.2f} flagged={nf}")
    rows = [(f, *pr(f)) for f in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8)]
    print("\nthreshold x | min_component | min_total | precision | recall | flagged")
    for f, p, r, nf in rows:
        print(f"{f:>11} | {cfg.min_component_frac*f:>13.4f} | {cfg.min_total_frac*f:>9.4f} | {p:>9.2f} | {r:>6.2f} | {nf:>7}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([r for _, _, r, _ in rows], [p for _, p, _, _ in rows], "o-")
    ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1.02), ylim=(0, 1.02), title="Missed-text flagging")
    fig.tight_layout()
    fig.savefig(out / "pr_curve.png", dpi=120)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--preds", required=True, type=Path, help="Folder of YOLO .txt files, or one JSON file")
    parser.add_argument("--pred-format", choices=["yolo", "ultralytics-json", "coco-json"], default="yolo")
    parser.add_argument("--out", type=Path, default=Path("output/uncovered_ink"))
    parser.add_argument("--labels", type=Path, help="CSV with columns filename, missed (0/1)")
    parser.add_argument("--debug-all", action="store_true", help="Save an overlay for every page, not only flagged ones")
    parser.add_argument("--sample", type=int, default=0, help="Process N random pages (0 = all)")
    parser.add_argument("--seed", type=int, default=0)
    for name, default in asdict(Config()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    args = parser.parse_args()
    cfg = Config(**{k: getattr(args, k) for k in asdict(Config())})

    pages = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMG_EXT)
    if args.sample:
        pages = random.Random(args.seed).sample(pages, min(args.sample, len(pages)))
    json_boxes = load_json_boxes(args.preds, args.pred_format) if args.pred_format != "yolo" else None

    rows = []
    for page in pages:
        img = cv2.imread(str(page))
        if img is None:
            print(f"skip unreadable {page.name}")
            continue
        h0, w0 = img.shape[:2]
        if json_boxes is not None:
            boxes = np.array(json_boxes.get(page.stem, []), dtype=float).reshape(-1, 4)
        else:
            boxes = load_boxes(args.preds / f"{page.stem}.txt", w0, h0)
        res = analyse(img, boxes, cfg.work_width / w0, cfg)
        flagged = is_flagged(res["total"], res["top"], cfg)
        rows.append(dict(filename=page.name, n_boxes=len(boxes), total_uncovered_frac=round(res["total"], 5),
                         max_component_frac=round(res["top"], 5), n_components=len(res["comps"]), flagged=flagged))
        if flagged or args.debug_all:
            save_overlay(res, args.out / "overlays" / f"{page.stem}.png", flagged)
        print(f"{page.name}: max={res['top']:.4f} total={res['total']:.4f} comps={len(res['comps'])} {'FLAG' if flagged else ''}")

    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "results.csv", index=False)
    print(f"\nPages processed: {len(df)}\nPages flagged:   {int(df.flagged.sum())}\nResults: {args.out / 'results.csv'}")
    if args.labels:
        evaluate(df, args.labels, cfg, args.out)


if __name__ == "__main__":
    main()
