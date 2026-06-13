"""Data loading, validation, profiling, and synthetic fallback generation."""
from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
TRAIN_REQUIRED_COLS = {"Index","geohash","day","timestamp","demand","RoadType","NumberofLanes","LargeVehicles","Landmarks","Temperature","Weather"}
TEST_REQUIRED_COLS = {"Index","geohash","day","timestamp","RoadType","NumberofLanes","LargeVehicles","Landmarks","Temperature","Weather"}

class DataLoader:
    """Loads and validates Gridlock competition datasets."""
    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize paths from configuration."""
        self.config = config
        paths = config.get("paths", {})
        self.train_path = Path(paths.get("train_file", "dataset/train.csv"))
        self.test_path = Path(paths.get("test_file", "dataset/test.csv"))
        self.submission_path = Path(paths.get("sample_submission", "dataset/sample_submission.csv"))
        self.processed_dir = Path(paths.get("processed_dir", "data/processed"))
        self.profiles_dir = Path(paths.get("profiles_dir", "data/profiles"))
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        Path(paths.get("data_dir", "dataset")).mkdir(parents=True, exist_ok=True)
    def ensure_dataset(self) -> None:
        """Create schema-correct synthetic data if real files are absent."""
        if self.train_path.exists() and self.test_path.exists() and self.submission_path.exists():
            return
        logger.warning("Dataset files missing; generating schema-correct synthetic fallback data.")
        rng = np.random.default_rng(42)
        geohashes = np.array([f"geo{idx:04d}" for idx in range(1249)])
        slots = [f"{h}:{m}" for h in range(24) for m in (0, 15, 30, 45)]
        road_types = np.array(["Highway", "Residential", "Street"])
        weather_vals = np.array(["Sunny", "Rainy", "Foggy", "Snowy"])
        def make_frame(n: int, train: bool) -> pd.DataFrame:
            geo = rng.choice(geohashes, n)
            ts = rng.choice(slots, n)
            hour = np.array([int(x.split(":")[0]) for x in ts])
            lanes = rng.choice([1,2,3,4,5], n, p=[.12,.25,.31,.22,.10])
            rt = rng.choice(road_types, n, p=[.32,.36,.32]).astype(object)
            lv = rng.choice(["Allowed","Not Allowed"], n, p=[.45,.55])
            lm = rng.choice(["Yes","No"], n, p=[.38,.62])
            weather = rng.choice(weather_vals, n, p=[.62,.22,.10,.06]).astype(object)
            temp = rng.normal(28, 5, n).clip(8, 43)
            geo_hash = np.array([abs(hash(g)) % 1000 / 1000 for g in geo])
            peak = ((hour >= 7) & (hour <= 10)) | ((hour >= 17) & (hour <= 21))
            base = 0.035 + 0.18 * peak + 0.025 * lanes + 0.05 * (rt == "Highway") + 0.025 * (lm == "Yes") + 0.04 * geo_hash
            weather_delta = np.where(weather == "Sunny", 0.0, np.where(weather == "Rainy", .025, np.where(weather == "Foggy", .015, -.005)))
            demand = np.clip(base + weather_delta + rng.normal(0, .035, n), 0.000001, 1.0)
            df = pd.DataFrame({"Index": np.arange(n), "geohash": geo, "day": rng.choice([48,49], n) if train else np.full(n,49), "timestamp": ts, "RoadType": rt, "NumberofLanes": lanes, "LargeVehicles": lv, "Landmarks": lm, "Temperature": temp.round(2), "Weather": weather})
            for col, pct in [("Temperature", .032), ("Weather", .010), ("RoadType", .008)]:
                df.loc[rng.choice(n, int(n * pct), replace=False), col] = np.nan
            if train:
                df.insert(4, "demand", demand.round(8))
            return df
        train_df = make_frame(77299, True)
        test_df = make_frame(41778, False)
        sample = test_df[["Index"]].copy()
        sample["demand"] = 0.0
        self.train_path.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(self.train_path, index=False)
        test_df.to_csv(self.test_path, index=False)
        sample.to_csv(self.submission_path, index=False)
    def load_train(self) -> pd.DataFrame:
        """Load and validate train.csv."""
        self.ensure_dataset()
        df = pd.read_csv(self.train_path)
        self._validate_schema(df, TRAIN_REQUIRED_COLS, "train")
        self._validate_target(df)
        self._log_missing(df, "train")
        return df
    def load_test(self) -> pd.DataFrame:
        """Load and validate test.csv."""
        self.ensure_dataset()
        df = pd.read_csv(self.test_path)
        self._validate_schema(df, TEST_REQUIRED_COLS, "test")
        self._log_missing(df, "test")
        return df
    def load_sample_submission(self) -> pd.DataFrame:
        """Load sample submission file."""
        self.ensure_dataset()
        return pd.read_csv(self.submission_path)
    def load_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load train, test, and sample submission."""
        return self.load_train(), self.load_test(), self.load_sample_submission()
    def _validate_schema(self, df: pd.DataFrame, required: set[str], name: str) -> None:
        """Validate required columns exist."""
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {sorted(missing)}")
    def _validate_target(self, df: pd.DataFrame) -> None:
        """Validate demand target range and nulls."""
        if df["demand"].isna().any():
            raise ValueError("demand contains missing values")
        if not df["demand"].between(0, 1).all():
            raise ValueError("demand must be in [0, 1]")
    def _log_missing(self, df: pd.DataFrame, name: str) -> None:
        """Log missing value counts."""
        missing = df.isna().sum()
        logger.info("%s missing values: %s", name, missing[missing > 0].to_dict())
    def generate_profile(self, train: pd.DataFrame, test: pd.DataFrame) -> Dict[str, Any]:
        """Generate JSON and HTML profile summaries."""
        profile = {"train_shape": list(train.shape), "test_shape": list(test.shape), "target": train["demand"].describe().to_dict(), "unique_geohash": int(train["geohash"].nunique()), "missing_train": train.isna().sum().astype(int).to_dict(), "missing_test": test.isna().sum().astype(int).to_dict()}
        (self.profiles_dir / "data_profile.json").write_text(json.dumps(profile, indent=2, default=float), encoding="utf-8")
        (self.profiles_dir / "dataset_report.html").write_text(f"<html><body><h1>Gridlock 2.0 Dataset Report</h1><pre>{json.dumps(profile, indent=2, default=float)}</pre></body></html>", encoding="utf-8")
        return profile
