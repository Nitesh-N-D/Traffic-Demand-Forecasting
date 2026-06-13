"""Target transformation utilities."""
from __future__ import annotations
import numpy as np
class TargetTransformer:
    """Optional log1p target transformer."""
    def __init__(self, use_log: bool = False) -> None: self.use_log = use_log
    def transform(self, y: np.ndarray) -> np.ndarray: return np.log1p(y) if self.use_log else y
    def inverse_transform(self, y: np.ndarray) -> np.ndarray: return np.expm1(y) if self.use_log else y
