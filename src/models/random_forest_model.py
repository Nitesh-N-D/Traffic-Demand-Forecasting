"""Model wrapper for random_forest."""
from __future__ import annotations
from typing import Any, Dict
from sklearn.ensemble import RandomForestRegressor
from src.models.base_model import BaseDemandModel
class RandomForestModel(BaseDemandModel):
    """Sklearn-compatible random_forest demand regressor."""
    name = "random_forest"
    def build_model(self) -> Any:
        """Build model."""
        params: Dict[str, Any] = dict(random_state=42, n_estimators=90, max_depth=18, n_jobs=-1)
        params.update(self.params)
        return RandomForestRegressor(**params)
