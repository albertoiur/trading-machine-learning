"""
Classe abstrata base para todos os modelos de ML do pipeline.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Interface comum: train, predict, predict_proba, save, load."""

    @abstractmethod
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> None:
        """Treina o modelo."""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predição pontual."""
        pass

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilidade (para classificadores). Por defeito: (1 - p, p)."""
        pred = self.predict(X)
        if pred.ndim == 1 and np.issubdtype(pred.dtype, np.number):
            pred = np.clip(pred, 0, 1)
            return np.column_stack([1 - pred, pred])
        return pred

    @abstractmethod
    def save(self, path: Path | str) -> None:
        """Guarda o modelo em disco."""
        pass

    @classmethod
    @abstractmethod
    def load(cls, path: Path | str) -> "BaseModel":
        """Carrega o modelo de disco."""
        pass
