#!/usr/bin/env python3
"""Train the complete Gridlock demand forecasting pipeline."""
from __future__ import annotations
from src.utils.config import Config
from src.utils.logger import setup_logger
from src.data.load_data import DataLoader
from src.features.feature_engineering import FeatureEngineer
from src.training.trainer import Trainer
logger = setup_logger("train")
def main() -> None:
    """Load data, engineer features, train models, save artifacts."""
    cfg = Config("config.yaml").as_dict()
    loader = DataLoader(cfg)
    train, test, _ = loader.load_all()
    loader.generate_profile(train, test)
    fe = FeatureEngineer(cfg)
    X_train, X_test, y = fe.fit_transform(train, test)
    fe.save_processed(X_train, X_test, y, cfg["paths"]["processed_dir"])
    _, _, comparison = Trainer(cfg).train(X_train, y)
    logger.info("Training complete\n%s", comparison.to_string(index=False))
if __name__ == "__main__":
    main()
