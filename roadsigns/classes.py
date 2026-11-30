"""Loading the sign class list (``classes.json``) and per-group display colours."""

from __future__ import annotations

import json
from pathlib import Path

# Accent colour per sign group, keyed by the first digit of the sign code (Vienna-convention groups).
GROUP_COLORS: dict[str, tuple[int, int, int]] = {
    "1": (232, 52, 52),    # warning
    "2": (247, 186, 0),    # priority
    "3": (214, 36, 76),    # prohibitory
    "4": (40, 112, 240),   # mandatory
    "5": (0, 158, 232),    # information
    "6": (0, 172, 110),    # service
    "7": (160, 160, 160),  # additional plates
}
UNKNOWN_COLOR = (255, 0, 255)


def load_classes(path: str | Path) -> dict[int, dict]:
    """Read ``classes.json`` and index it by class id.

    Each entry has at least ``code`` (e.g. ``"3.24"``) and ``name`` (e.g. ``"Speed limit"``). Group fallback
    classes use codes such as ``"3.x"``.
    """
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(c["id"]): c for c in items}


def unknown_class(class_id: int) -> dict:
    """Placeholder entry for an id that is not in the class list (e.g. a model/catalogue mismatch)."""
    return {"id": class_id, "code": str(class_id), "name": "Unknown sign", "group": "?"}


def group_color(info: dict) -> tuple[int, int, int]:
    """Accent colour of a class, from its group (the code's first digit)."""
    return GROUP_COLORS.get(str(info["code"]).split(".")[0], UNKNOWN_COLOR)


def label_text(info: dict) -> str:
    """Single-line label, e.g. ``"3.24 Speed limit"``."""
    return f"{info['code']} {info['name']}"
