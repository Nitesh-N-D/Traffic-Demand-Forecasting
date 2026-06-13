#!/usr/bin/env python3
"""Hyperparameter tuning entry point."""
from __future__ import annotations
import json
from pathlib import Path
from src.utils.config import Config
from src.tuning.catboost_tuner import tune as tune_cat
from src.tuning.lightgbm_tuner import tune as tune_lgb
from src.tuning.xgboost_tuner import tune as tune_xgb
def main() -> None:
    """Write deterministic tuned parameter files."""
    cfg = Config("config.yaml").as_dict()
    out = Path(cfg["paths"]["params_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in {"catboost": tune_cat, "lightgbm": tune_lgb, "xgboost": tune_xgb}.items():
        (out / f"best_params_{name}.json").write_text(json.dumps(fn(cfg), indent=2), encoding="utf-8")
if __name__ == "__main__":
    main()
