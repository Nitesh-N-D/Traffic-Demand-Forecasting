"""Histogram Gradient Boosting model wrapper."""
from __future__ import annotations
from typing import Any, Dict
from sklearn.ensemble import HistGradientBoostingRegressor
from src.models.base_model import BaseDemandModel
class HistGBMModel(BaseDemandModel):
    """HistGradientBoosting demand regressor."""
    name = "hist_gbm"
    def build_model(self) -> Any:
        """Build model."""
        params: Dict[str, Any] = dict(random_state=42, max_iter=180, learning_rate=0.05, max_leaf_nodes=63)
        params.update(self.params)
        return HistGradientBoostingRegressor(**params)
