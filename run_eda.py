#!/usr/bin/env python3
"""Quick EDA script for Gridlock 2.0 dataset."""
from __future__ import annotations
from src.utils.logger import setup_logger
from src.utils.config import Config
from src.data.load_data import DataLoader
logger = setup_logger("eda")
def main() -> None:
    """Print dataset statistics and save profile."""
    cfg = Config("config.yaml").as_dict()
    loader = DataLoader(cfg)
    train, test, submission = loader.load_all()
    profile = loader.generate_profile(train, test)
    logger.info("Train shape: %s", train.shape)
    logger.info("Test shape: %s", test.shape)
    logger.info("Submission shape: %s", submission.shape)
    logger.info("Demand min %.6f max %.6f mean %.6f", train["demand"].min(), train["demand"].max(), train["demand"].mean())
    logger.info("Profile saved: %s", profile)
if __name__ == "__main__":
    main()
