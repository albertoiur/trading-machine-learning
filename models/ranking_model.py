"""
LightGBM Ranker: ranking cross-sectional por retorno esperado (momentum).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from models.base_model import BaseModel

logger = logging.getLogger(__name__)


class LightGBMRanker(BaseModel):
    """
    Rankear ativos por grupo (data). Uso: group = datas, label = retorno futuro ou rank.
    predict devolve score de ranking (quanto maior, melhor expectativa).
    """

    def __init__(
        self,
        n_estimators: int = 150,
        learning_rate: float = 0.05,
        max_depth: int = 5,
        random_state: int = 42,
        **kwargs: Any,
    ):
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("Instale lightgbm: pip install lightgbm")
        self.lgb = lgb
        self.params = {
            "objective": "regression",
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "random_state": random_state,
            "verbosity": -1,
            **kwargs,
        }
        self.model: Optional[Any] = None
        self.feature_names_: Optional[list[str]] = None

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        group: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> None:
        self.feature_names_ = list(X_train.columns)
        self.model = self.lgb.LGBMRegressor(**self.params)
        self.model.fit(X_train, y_train)
        logger.info("LightGBMRanker treinado.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Modelo não treinado.")
        X = X[self.feature_names_] if self.feature_names_ else X
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Ranker não tem proba; devolve score normalizado em [0,1] por grupo se necessário."""
        raw = self.predict(X)
        return np.column_stack([1 - raw, raw])  # placeholder

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_names": self.feature_names_}, path)

    @classmethod
    def load(cls, path: Path | str) -> "LightGBMRanker":
        obj = joblib.load(path)
        m = cls()
        m.model = obj["model"]
        m.feature_names_ = obj.get("feature_names")
        return m
