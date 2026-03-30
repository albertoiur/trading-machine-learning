"""
Logistic Regression Meta-Model: combina previsões de vários modelos (probabilidades/scores).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from models.base_model import BaseModel

logger = logging.getLogger(__name__)


class LogisticMetaModel(BaseModel):
    """
    Recebe várias colunas de previsões (ex: prob_lgb, prob_regime, vol_score)
    e combina com regressão logística regularizada.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 500, random_state: int = 42):
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.model: Optional[LogisticRegression] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names_: Optional[list[str]] = None

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        **kwargs: Any,
    ) -> None:
        self.feature_names_ = list(X_train.columns)
        self.scaler = StandardScaler()
        Xs = self.scaler.fit_transform(X_train)
        y_binary = (y_train > 0).astype(int) if np.issubdtype(y_train.dtype, np.floating) else y_train
        self.model = LogisticRegression(C=self.C, max_iter=self.max_iter, random_state=self.random_state)
        self.model.fit(Xs, y_binary)
        logger.info("LogisticMetaModel treinado com %d features.", len(self.feature_names_))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Modelo não treinado.")
        X = X[self.feature_names_] if self.feature_names_ else X
        Xs = self.scaler.transform(X)
        return self.model.predict(Xs).astype(float)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Modelo não treinado.")
        X = X[self.feature_names_] if self.feature_names_ else X
        Xs = self.scaler.transform(X)
        return self.model.predict_proba(Xs)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "scaler": self.scaler,
            "feature_names": self.feature_names_,
        }, path)

    @classmethod
    def load(cls, path: Path | str) -> "LogisticMetaModel":
        obj = joblib.load(path)
        m = cls()
        m.model = obj["model"]
        m.scaler = obj["scaler"]
        m.feature_names_ = obj.get("feature_names")
        return m
