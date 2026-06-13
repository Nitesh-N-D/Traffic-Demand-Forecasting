"""Model wrapper for catboost."""
from __future__ import annotations
from typing import Any, Dict
from sklearn.ensemble import HistGradientBoostingRegressor
from src.models.base_model import BaseDemandModel
class CatBoostModel(BaseDemandModel):
    """Sklearn-compatible catboost demand regressor."""
    name = "catboost"
    def build_model(self) -> Any:
        """Build model."""
        params: Dict[str, Any] = dict(random_state=42, max_iter=90, learning_rate=0.08, max_leaf_nodes=31)
        params.update(self.params)
        params.pop("n_estimators", None)
        return HistGradientBoostingRegressor(**params)
