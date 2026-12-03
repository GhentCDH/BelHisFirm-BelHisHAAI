""" Which GLM-OCR checkpoint the pipeline reads with. By default the fine-tuned model on the Hugging Face Hub
(GhentCDH/GLM-BelHisFirm-OCR-Tabular: tables as HTML grids as well as plain text, see src/utils/glm_training),
downloaded into the Hugging Face cache on first use. A local merged checkpoint folder or another Hugging Face id can
be given instead (--glm-checkpoint).

Kept here, apart from glm_ocr_engine.py, so the dashboard and the CLI's argument checks can use it without importing
torch (the packages under src/processors and src/utils import the whole pipeline).
src/utils/start_glm_ocr_vllm.sh serves the same default.
"""

from __future__ import annotations

import re
from pathlib import Path

BASE_MODEL_ID = "zai-org/GLM-OCR"
DEFAULT_MODEL_ID = "GhentCDH/GLM-BelHisFirm-OCR-Tabular"

_HF_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


def resolve_checkpoint(value: str | Path | None) -> str:
    """ The GLM-OCR checkpoint to load for VALUE: DEFAULT_MODEL_ID when it is empty, the absolute path of a local
        folder when it exists, else VALUE as a Hugging Face id (owner/name).

        Raises ValueError for a path that is neither, e.g. a mistyped model/glm-ocr-v2: an owner/name whose owner is
        a folder here is taken for a local path, so it is not looked up on the Hub. """

    if not value:
        return DEFAULT_MODEL_ID
    text = str(value).strip()
    path = Path(text).expanduser()
    if path.is_dir():
        return str(path.resolve())
    if _HF_ID.match(text) and not Path(text.split("/")[0]).is_dir():
        return text
    raise ValueError(f"GLM-OCR checkpoint not found: {text} (give a merged checkpoint folder or a Hugging Face id "
                     f"such as {DEFAULT_MODEL_ID})")
