"""Cross-validation utilities."""
from __future__ import annotations
from typing import Iterator, Tuple
import numpy as np
from sklearn.model_selection import KFold
class CrossValidator:
    """KFold cross-validator wrapper."""
    def __init__(self, n_folds: int = 5, random_seed: int = 42) -> None:
        self.n_folds = n_folds
        self.random_seed = random_seed
    def split(self, X, y) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Yield train and validation indices."""
        yield from KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_seed).split(X, y)
