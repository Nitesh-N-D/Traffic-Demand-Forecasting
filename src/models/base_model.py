"""Base model abstractions for tabular regressors."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd
class BaseDemandModel:
    """Base wrapper exposing fit/predict/save/load."""
    name = "base"
    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        self.params = params or {}
        self.model: Any = None
    def build_model(self) -> Any:
        """Create model object."""
        raise NotImplementedError
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "BaseDemandModel":
        """Fit model."""
        self.model = self.build_model()
        self.model.fit(X, y)
        return self
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict clipped demand values."""
        if self.model is None:
            raise RuntimeError(f"{self.name} is not fitted")
        return np.clip(np.asarray(self.model.predict(X), dtype=float), 0, 1)
    def feature_importance(self, feature_names: list[str]) -> pd.DataFrame:
        """Return feature importance dataframe."""
        imp = getattr(self.model, "feature_importances_", np.zeros(len(feature_names))) if self.model is not None else np.zeros(len(feature_names))
        return pd.DataFrame({"feature": feature_names, "importance": np.asarray(imp, dtype=float)}).sort_values("importance", ascending=False)
    def save(self, path: str | Path) -> None:
        """Persist model with joblib."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
    @staticmethod
    def load(path: str | Path) -> "BaseDemandModel":
        """Load saved model wrapper."""
        return joblib.load(path)
