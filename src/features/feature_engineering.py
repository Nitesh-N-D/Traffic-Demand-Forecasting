"""Feature engineering for tabular demand forecasting."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Tuple
import logging
import numpy as np
import pandas as pd
logger = logging.getLogger(__name__)
class FeatureEngineer:
    """Transforms raw Gridlock rows into model-ready numeric features."""
    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize feature engineer."""
        self.config = config
        self.geohash_freq: Dict[str, float] = {}
        self.prefix4_freq: Dict[str, float] = {}
        self.prefix5_freq: Dict[str, float] = {}
        self.geohash_codes: Dict[str, int] = {}
        self.prefix4_codes: Dict[str, int] = {}
        self.prefix5_codes: Dict[str, int] = {}
        self.feature_columns: list[str] = []
    def fit_transform(self, train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        """Fit encoders on train and transform train/test."""
        y = train["demand"].to_numpy(dtype=float)
        self._fit_frequency_maps(train)
        X_train = self.transform(train.drop(columns=["demand"]))
        X_test = self.transform(test)
        self.feature_columns = list(X_train.columns)
        X_test = X_test.reindex(columns=self.feature_columns, fill_value=0.0)
        return X_train, X_test, y
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform raw rows into numeric features."""
        out = df.copy()
        out["RoadType"] = out["RoadType"].fillna("Unknown")
        out["Weather"] = out["Weather"].fillna("Unknown")
        out["Temperature"] = out["Temperature"].fillna(out["Temperature"].median() if out["Temperature"].notna().any() else 28.0)
        hour_min = out["timestamp"].astype(str).str.split(":", expand=True).astype(int)
        out["hour"] = hour_min[0]
        out["minute"] = hour_min[1]
        out["time_slot"] = out["hour"] * 4 + out["minute"] // 15
        angle = 2 * np.pi * out["time_slot"] / 96
        out["sin_hour"] = np.sin(angle)
        out["cos_hour"] = np.cos(angle)
        out["is_morning_peak"] = out["hour"].between(7, 10).astype(int)
        out["is_evening_peak"] = out["hour"].between(17, 21).astype(int)
        out["is_night"] = ((out["hour"] < 6) | (out["hour"] >= 22)).astype(int)
        out["large_vehicles_binary"] = (out["LargeVehicles"] == "Allowed").astype(int)
        out["landmarks_binary"] = (out["Landmarks"] == "Yes").astype(int)
        out["bad_weather"] = out["Weather"].isin(["Rainy", "Foggy", "Snowy"]).astype(int)
        out["geohash_prefix4"] = out["geohash"].astype(str).str[:4]
        out["geohash_prefix5"] = out["geohash"].astype(str).str[:5]
        out["geohash_freq"] = out["geohash"].map(self.geohash_freq).fillna(0.0)
        out["geohash_prefix4_freq"] = out["geohash_prefix4"].map(self.prefix4_freq).fillna(0.0)
        out["geohash_prefix5_freq"] = out["geohash_prefix5"].map(self.prefix5_freq).fillna(0.0)
        out["geohash_code"] = out["geohash"].map(self.geohash_codes).fillna(-1).astype(float)
        out["geohash_prefix4_code"] = out["geohash_prefix4"].map(self.prefix4_codes).fillna(-1).astype(float)
        out["geohash_prefix5_code"] = out["geohash_prefix5"].map(self.prefix5_codes).fillna(-1).astype(float)
        out["lanes_x_peak"] = out["NumberofLanes"] * (out["is_morning_peak"] + out["is_evening_peak"])
        out["temp_x_bad_weather"] = out["Temperature"] * out["bad_weather"]
        cat_cols = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]
        encoded = pd.get_dummies(out[cat_cols], prefix=cat_cols, dtype=float)
        numeric_cols = ["day","NumberofLanes","Temperature","hour","minute","time_slot","sin_hour","cos_hour","is_morning_peak","is_evening_peak","is_night","large_vehicles_binary","landmarks_binary","bad_weather","geohash_freq","geohash_prefix4_freq","geohash_prefix5_freq","geohash_code","geohash_prefix4_code","geohash_prefix5_code","lanes_x_peak","temp_x_bad_weather"]
        features = pd.concat([out[numeric_cols].astype(float).reset_index(drop=True), encoded.reset_index(drop=True)], axis=1)
        if self.feature_columns:
            features = features.reindex(columns=self.feature_columns, fill_value=0.0)
        return features
    def _fit_frequency_maps(self, train: pd.DataFrame) -> None:
        """Fit frequency maps from training data only."""
        n = len(train)
        self.geohash_freq = (train["geohash"].value_counts() / n).to_dict()
        prefix4 = train["geohash"].astype(str).str[:4]
        prefix5 = train["geohash"].astype(str).str[:5]
        self.prefix4_freq = (prefix4.value_counts() / n).to_dict()
        self.prefix5_freq = (prefix5.value_counts() / n).to_dict()
        self.geohash_codes = {value: idx for idx, value in enumerate(sorted(train["geohash"].astype(str).unique()))}
        self.prefix4_codes = {value: idx for idx, value in enumerate(sorted(prefix4.unique()))}
        self.prefix5_codes = {value: idx for idx, value in enumerate(sorted(prefix5.unique()))}
    def save_processed(self, X_train: pd.DataFrame, X_test: pd.DataFrame, y: np.ndarray, output_dir: str = "data/processed") -> None:
        """Save processed feature matrices."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        train = X_train.copy()
        train["demand"] = y
        train.to_pickle(Path(output_dir) / "train_features.parquet")
        X_test.to_pickle(Path(output_dir) / "test_features.parquet")
