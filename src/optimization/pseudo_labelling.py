"""Pseudo-labelling for high-confidence test predictions."""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
logger = logging.getLogger(__name__)
class PseudoLabeller:
    """Adds high-confidence pseudo-labelled test rows to training."""
    def __init__(self, confidence_threshold: float = 0.01, max_pseudo_ratio: float = 0.3) -> None:
        self.confidence_threshold = confidence_threshold
        self.max_pseudo_ratio = max_pseudo_ratio
    def create_pseudo_dataset(self, X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, test_predictions_folds: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
        mean_preds = test_predictions_folds.mean(axis=1)
        std_preds = test_predictions_folds.std(axis=1)
        max_pseudo = int(len(X_train) * self.max_pseudo_ratio)
        selected = np.argsort(std_preds)[:min(max_pseudo, int((std_preds < self.confidence_threshold).sum()))]
        if len(selected) == 0:
            return X_train, y_train
        return pd.concat([X_train, X_test.iloc[selected].reset_index(drop=True)], ignore_index=True), np.concatenate([y_train, mean_preds[selected]])
