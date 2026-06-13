"""Model wrapper for lightgbm."""
from __future__ import annotations
from typing import Any, Dict
from sklearn.ensemble import ExtraTreesRegressor
from src.models.base_model import BaseDemandModel
class LightGBMModel(BaseDemandModel):
    """Sklearn-compatible lightgbm demand regressor."""
    name = "lightgbm"
    def build_model(self) -> Any:
        """Build model."""
        params: Dict[str, Any] = dict(random_state=42, n_estimators=120, max_depth=18, n_jobs=-1)
        params.update(self.params)
        return ExtraTreesRegressor(**params)
