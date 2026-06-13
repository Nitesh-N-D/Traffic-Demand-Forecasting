"""Deterministic lightgbm tuning fallback."""
from __future__ import annotations
from typing import Any, Dict
def tune(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return current lightgbm params."""
    return dict(config.get("lightgbm", {}))
