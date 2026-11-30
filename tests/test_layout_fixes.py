"""Tests for the layout fixes of src/checks/uncovered_ink.py (fix_regions), which VisionAnalyzer.detect_layout applies.

Usage:
    uv run pytest tests
"""

import cv2
import numpy as np

from src.checks.uncovered_ink import Config, fix_regions
from src.processors.record_processor.data import ConfigParameter

TEXT = "Lorem ipsum dolor sit amet, consectetur"
FONT, SCALE, THICKNESS = cv2.FONT_HERSHEY_DUPLEX, 1.2, 4  # bold enough to have the stroke height of print
PITCH = 40  # line spacing close to the scans: lines of a block are joined, a block is not
WIDTH, HEIGHT = 2000, 2800


def write_lines(page: np.ndarray, y: int, count: int) -> None:
    for number in range(count):
        cv2.putText(page, TEXT, (250, y + number * PITCH), FONT, SCALE, (30, 30, 30), THICKNESS)


def make_page() -> tuple[np.ndarray, list[dict]]:
    """ A page (BGR) with three blocks of text:
        - 6 lines from y 300, with a Text box that stops below the 5th, so the 6th is missed
        - 4 lines from y 1400 without a box
        - 3 lines from y 2200 inside a box """

    page = np.full((HEIGHT, WIDTH, 3), 235, np.uint8)
    write_lines(page, 300, 6)
    write_lines(page, 1400, 4)
    write_lines(page, 2200, 3)
    (text_width, _), baseline = cv2.getTextSize(TEXT, FONT, SCALE, THICKNESS)
    regions = [
        {"bbox": [230, 250, 260 + text_width, 300 + 4 * PITCH + baseline], "label": "Text", "confidence": 0.9},
        {"bbox": [230, 2150, 260 + text_width, 2200 + 2 * PITCH + baseline], "label": "Text", "confidence": 0.8},
    ]
    return page, regions


def test_correct_extends_the_box_with_the_line_below_it():
    page, regions = make_page()
    original = [dict(region) for region in regions]
    fixed, _ = fix_regions(page, regions, Config(), correct=True, missing=False)

    assert len(fixed) == 2
    assert fixed[0].get("corrected") and fixed[0]["bbox"][3] >= 300 + 5 * PITCH  # now includes the 6th line
    assert not fixed[1].get("corrected") and fixed[1]["bbox"] == original[1]["bbox"]
    assert regions == original  # the input is not changed


def test_missing_adds_a_text_region_for_the_uncovered_block():
    page, regions = make_page()
    fixed, _ = fix_regions(page, regions, Config(), correct=True, missing=True)

    missed = [region for region in fixed if region.get("missed")]
    assert len(missed) == 1  # the 6th line was corrected instead
    x1, y1, x2, y2 = missed[0]["bbox"]
    assert missed[0]["label"] == "Text" and missed[0]["confidence"] == 0.0
    assert y1 < 1400 - 20 and y2 > 1400 + 3 * PITCH and x1 <= 260  # the whole uncovered block


def test_without_correct_the_line_below_the_box_is_missed():
    page, regions = make_page()
    fixed, _ = fix_regions(page, regions, Config(), correct=False, missing=True)

    missed = sorted(region["bbox"][1] for region in fixed if region.get("missed"))
    assert len(missed) == 2 and missed[0] < 600 < missed[1]


def test_no_flows_leaves_the_regions_alone():
    page, regions = make_page()
    fixed, _ = fix_regions(page, regions, Config(), correct=False, missing=False)
    assert fixed == regions


def test_layout_fixes_are_on_by_default():
    config = ConfigParameter(50, 0.85, 0.4, 200, 300, True, set(), set())
    assert config.correct_bbox and config.missing_bbox
