""" Draws the layout regions of a page, to check them by eye: used by the pipeline's --output-layout (a layout/ folder
    in every record) and by src/utils/yolo_training/visualize.py, so both look the same.

    - every region in its class colour, labelled with its class and confidence, "corrected" when the layout fixes
      extended it (see uncovered_ink.fix_regions)
    - Text regions added for missed text in red, labelled "Text missed" with their share of the page and lines
    - under the boxes, optionally, the heatmap of the ink outside every box (blue = paper texture, yellow to red = text)
"""

import cv2
import numpy as np

from ultralytics.utils.plotting import Annotator, colors

from src.checks.uncovered_ink import Config as InkConfig, analyse

RED = (255, 0, 0)  # the pages are RGB


def ink_heatmap(page: np.ndarray, heat: np.ndarray, saturation: float = 0.6) -> np.ndarray:
    """ PAGE (RGB array) with HEAT (uncovered_ink.ink_heat at working scale, 0 under the boxes) blended in.
        Shares of SATURATION and up are the hottest colour. At 0.6 the threshold for missed text (heat_min 0.3) is
        the middle of the scale: yellow to red counts as text, blue is paper texture.
    """

    heat = np.clip(heat / saturation, 0, 1)
    heat = cv2.resize(heat, (page.shape[1], page.shape[0]), interpolation=cv2.INTER_LINEAR)

    color = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = (np.sqrt(heat) * 0.65)[..., None]  # sqrt: faint ink still shows
    return (page * (1 - alpha) + color * alpha).astype(np.uint8)


def uncovered_heat(page: np.ndarray, regions: list[dict]) -> np.ndarray:
    """ The heat of the ink of PAGE (RGB array) outside every region that is not itself an added missed-text region. """

    boxes = np.array([region["bbox"] for region in regions if not region.get("missed")], dtype=float).reshape(-1, 4)
    config = InkConfig()
    return analyse(cv2.cvtColor(page, cv2.COLOR_RGB2BGR), boxes, config.work_width / page.shape[1], config)["heat"]


def draw_layout(page: np.ndarray, regions: list[dict], class_names: dict[int, str], heat: np.ndarray | None = None) -> np.ndarray:
    """ PAGE (RGB array) with its layout REGIONS drawn on it, over the HEAT of the uncovered ink when given.
        CLASS_NAMES (the YOLO model's names) pick the colour of every class, as in the YOLO predictions. """

    if heat is not None:
        page = ink_heatmap(page, heat)
    class_index = {label: index for index, label in class_names.items()}

    # Drawn with OpenCV on an array, the PIL drawing sizes its labels to the image and covers half the page
    annotator = Annotator(np.ascontiguousarray(page), line_width=3, pil=False)
    for region in regions:
        if region.get("missed"):
            label, color = f"Text missed {region['ink'] * 100:.2f}% ~{region['lines']} lines", RED
        else:
            label = f"{region['label']} {region['confidence']:.2f}" + (" corrected" if region.get("corrected") else "")
            color = colors(class_index.get(region["label"], len(class_index)))
        annotator.box_label(region["bbox"], label, color=color)
    return annotator.result()
