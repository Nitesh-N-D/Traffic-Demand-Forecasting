"""Regression metrics for demand forecasting."""
from __future__ import annotations
from typing import Dict
import numpy as np

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute root mean squared error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean absolute error."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp)))

def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return core regression metrics."""
    clipped = np.clip(y_pred, 0, 1)
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred), "rmse_clipped": rmse(y_true, clipped)}
