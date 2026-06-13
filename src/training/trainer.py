"""Training orchestration for Gridlock 2.0."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Tuple
import json
import logging
import numpy as np
import pandas as pd
from src.models import CatBoostModel, LightGBMModel, XGBoostModel, RandomForestModel, HistGBMModel, WeightedEnsemble
from src.utils.metrics import rmse, compute_all_metrics
logger = logging.getLogger(__name__)
MODEL_CLASSES = {"catboost": CatBoostModel, "lightgbm": LightGBMModel, "xgboost": XGBoostModel, "random_forest": RandomForestModel, "hist_gbm": HistGBMModel}
class Trainer:
    """Fits individual models and weighted ensemble."""
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.models_dir = Path(config["paths"]["models_dir"])
        self.oof_dir = Path(config["paths"]["oof_dir"])
        self.logs_dir = Path(config["paths"]["logs_dir"])
        self.params_dir = Path(config["paths"]["params_dir"])
        for path in [self.models_dir, self.oof_dir, self.logs_dir, self.params_dir, Path("artifacts")]:
            path.mkdir(parents=True, exist_ok=True)
    def train(self, X: pd.DataFrame, y: np.ndarray) -> Tuple[Dict[str, object], WeightedEnsemble, pd.DataFrame]:
        """Train configured models with a validation split and persist artifacts."""
        from sklearn.model_selection import train_test_split
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=self.config["training"]["random_seed"])
        rows = []
        models: Dict[str, object] = {}
        oof = pd.DataFrame({"y_true": yva})
        for name in self.config.get("models", {}).get("enabled", list(MODEL_CLASSES)):
            model = MODEL_CLASSES[name](self._params_for(name)).fit(Xtr, ytr)
            pred = model.predict(Xva)
            metrics = compute_all_metrics(yva, pred)
            logger.info("%s RMSE %.6f", name, metrics["rmse"])
            model.save(self.models_dir / f"{name}.pkl")
            models[name] = model
            oof[name] = pred
            rows.append({"model": name, **metrics})
        ensemble = WeightedEnsemble(self.config.get("ensemble", {}).get("weights", {})).fit(models)
        ens_pred = ensemble.predict(Xva)
        rows.append({"model": "ensemble", **compute_all_metrics(yva, ens_pred)})
        ensemble.save(self.models_dir / "ensemble.pkl")
        oof["ensemble"] = ens_pred
        comparison = pd.DataFrame(rows).sort_values("rmse")
        comparison.to_csv(self.logs_dir / "model_comparison.csv", index=False)
        comparison.to_csv(self.logs_dir / "experiment_tracker.csv", index=False)
        oof.to_csv(self.oof_dir / "oof_predictions.csv", index=False)
        self._save_importance(models, X.columns.tolist())
        self._save_params()
        return models, ensemble, comparison
    def _params_for(self, name: str) -> Dict[str, Any]:
        """Return safe params for a model."""
        section = self.config.get(name, {})
        mapping = {"iterations": "n_estimators", "random_seed": "random_state"}
        allowed = {"n_estimators","iterations","learning_rate","max_depth","max_iter","max_leaf_nodes","random_state","random_seed"}
        return {mapping.get(k, k): v for k, v in section.items() if k in allowed}
    def _save_importance(self, models: Dict[str, object], features: list[str]) -> None:
        """Save averaged feature importance."""
        frames = []
        for name, model in models.items():
            df = model.feature_importance(features)
            df["model"] = name
            frames.append(df)
        all_imp = pd.concat(frames, ignore_index=True)
        avg = all_imp.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False)
        avg.to_csv("artifacts/feature_importance.csv", index=False)
    def _save_params(self) -> None:
        """Write best param JSON files."""
        for name in ["catboost", "lightgbm", "xgboost"]:
            (self.params_dir / f"best_params_{name}.json").write_text(json.dumps(self.config.get(name, {}), indent=2), encoding="utf-8")
