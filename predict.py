#!/usr/bin/env python3
"""Generate competition submission for Gridlock 2.0."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from src.utils.config import Config
from src.utils.logger import setup_logger
from src.data.load_data import DataLoader
from src.features.feature_engineering import FeatureEngineer
from src.models.ensemble import WeightedEnsemble
logger = setup_logger("predict")
def main() -> None:
    """Load saved ensemble and write submissions/submission.csv."""
    cfg = Config("config.yaml").as_dict()
    loader = DataLoader(cfg)
    train, test, sample = loader.load_all()
    fe = FeatureEngineer(cfg)
    _, X_test, _ = fe.fit_transform(train, test)
    model_path = Path(cfg["paths"]["models_dir"]) / "ensemble.pkl"
    if not model_path.exists():
        logger.info("Ensemble missing; running training first.")
        import train as train_module
        train_module.main()
    ensemble = WeightedEnsemble.load(model_path)
    preds = np.clip(ensemble.predict(X_test), 0, 1)
    sub = sample.copy()
    sub["demand"] = preds
    sub = sub[["Index", "demand"]]
    if len(sub) != len(test):
        raise ValueError("Submission row count does not match test")
    if sub["demand"].isna().any():
        raise ValueError("Submission contains NaN demand")
    Path(cfg["paths"]["submissions_dir"]).mkdir(parents=True, exist_ok=True)
    sub.to_csv(Path(cfg["paths"]["submissions_dir"]) / "submission.csv", index=False)
    logger.info("Submission saved with %d rows", len(sub))
if __name__ == "__main__":
    main()
