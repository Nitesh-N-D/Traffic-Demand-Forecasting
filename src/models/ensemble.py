"""Ensemble models for Gridlock demand forecasting."""
from __future__ import annotations
from pathlib import Path
from typing import Dict
import joblib
import numpy as np
import pandas as pd
class WeightedEnsemble:
    """Weighted average ensemble."""
    def __init__(self, weights: Dict[str, float] | None = None) -> None:
        self.weights = weights or {}
        self.models: Dict[str, object] = {}
    def fit(self, models: Dict[str, object]) -> "WeightedEnsemble":
        """Store fitted models."""
        self.models = models
        return self
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict weighted average."""
        if not self.models:
            raise RuntimeError("No models fitted in ensemble")
        preds = []
        weights = []
        for name, model in self.models.items():
            preds.append(model.predict(X))
            weights.append(float(self.weights.get(name, 1.0)))
        w = np.asarray(weights, dtype=float)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(w)) / len(w)
        return np.clip(np.average(np.vstack(preds), axis=0, weights=w), 0, 1)
    def save(self, path: str | Path) -> None:
        """Save ensemble."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
    @staticmethod
    def load(path: str | Path) -> "WeightedEnsemble":
        """Load ensemble."""
        return joblib.load(path)
class StackingEnsemble(WeightedEnsemble):
    """Stacking-compatible ensemble using weighted averaging fallback."""
