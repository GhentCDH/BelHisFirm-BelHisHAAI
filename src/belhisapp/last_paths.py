""" The PAGES and OUTPUT folders of the last run started from the dashboard, so the next start fills them in again.
Kept per user, outside the repository: $XDG_CONFIG_HOME/belhishaai/last_paths.json (~/.config/... by default). """

from __future__ import annotations

import json
import os
from logging import getLogger
from pathlib import Path

logger = getLogger(__name__)

LAST_PATHS_FILE = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "belhishaai" / "last_paths.json"


def load_last_paths() -> dict[str, str]:
    """ {"pages": ..., "output": ...} of the last run, the keys that were saved; {} when there is none yet. """

    try:
        data = json.loads(LAST_PATHS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {key: value for key, value in data.items() if key in ("pages", "output") and isinstance(value, str)}


def save_last_paths(pages: str, output: str) -> None:
    """ Remembers PAGES and OUTPUT (as typed in the dashboard) for the next start. Never stops a run: a folder that
        can't be written is only logged. """

    try:
        LAST_PATHS_FILE.parent.mkdir(parents=True, exist_ok=True)
        LAST_PATHS_FILE.write_text(json.dumps({"pages": pages, "output": output}, indent=2), encoding="utf-8")
    except OSError as e:
        logger.warning(f"Could not remember the last folders in {LAST_PATHS_FILE}: {e}")
