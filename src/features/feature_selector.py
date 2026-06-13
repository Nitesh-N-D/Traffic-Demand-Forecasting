"""Feature selection using importance scores."""
from __future__ import annotations
import logging
from typing import List, Optional
import pandas as pd
logger = logging.getLogger(__name__)
class FeatureSelector:
    """Select features by normalized importance threshold or top N."""
    def __init__(self, strategy: str = "threshold", threshold: float = 0.001, top_n: Optional[int] = None) -> None:
        self.strategy = strategy
        self.threshold = threshold
        self.top_n = top_n
        self.selected_features: List[str] = []
        self.dropped_features: List[str] = []
    def fit(self, importance_df: pd.DataFrame) -> "FeatureSelector":
        """Fit selector from feature importance DataFrame."""
        df = importance_df.copy()
        total = df["importance"].sum()
        df["importance_normalized"] = df["importance"] / total if total > 0 else 0.0
        if self.strategy == "threshold":
            selected = df[df["importance_normalized"] >= self.threshold]["feature"].tolist()
        elif self.strategy == "top_n" and self.top_n:
            selected = df.nlargest(self.top_n, "importance")["feature"].tolist()
        else:
            selected = df["feature"].tolist()
        self.selected_features = selected
        self.dropped_features = [f for f in df["feature"].tolist() if f not in selected]
        logger.info("FeatureSelector kept %d features", len(selected))
        return self
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return selected columns."""
        return X[[f for f in self.selected_features if f in X.columns]]
