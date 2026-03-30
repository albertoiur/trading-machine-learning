"""
LightGBM: modelo principal para previsão de retorno e probabilidade de subida.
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


class LightGBMReturnModel(BaseModel):
    """
    Previsão de retorno esperado (5-10 dias) e probabilidade de retorno positivo.
    Output: expected_return, probability_positive.
    """

    def __init__(
        self,
        objective: str = "regression",
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        num_leaves: int = 31,
        random_state: int = 42,
        **kwargs: Any,
    ):
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("Instale lightgbm: pip install lightgbm")
        self.lgb = lgb
        self.params = {
            "objective": objective,
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "random_state": random_state,
            "verbosity": -1,
            **kwargs,
        }
        self.regressor: Optional[Any] = None
        self.classifier: Optional[Any] = None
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
        # Regressor para retorno esperado
        params_reg = {**self.params, "objective": "regression"}
        self.regressor = self.lgb.LGBMRegressor(**params_reg)
        self.regressor.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)] if X_val is not None and y_val is not None else None,
        )
        # Classificador para P(up)
        y_binary = (y_train > 0).astype(int)
        params_clf = {**self.params, "objective": "binary"}
        self.classifier = self.lgb.LGBMClassifier(**params_clf)
        y_val_bin = (y_val > 0).astype(int) if y_val is not None else None
        self.classifier.fit(
            X_train, y_binary,
            eval_set=[(X_val, y_val_bin)] if X_val is not None and y_val_bin is not None else None,
        )
        logger.info("LightGBM treinado: regressor + classificador.")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Retorna retorno esperado (regressor)."""
        if self.regressor is None:
            raise RuntimeError("Modelo não treinado.")
        X = X[self.feature_names_] if self.feature_names_ else X
        return self.regressor.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilidade de retorno positivo (classificador)."""
        if self.classifier is None:
            return super().predict_proba(X)
        X = X[self.feature_names_] if self.feature_names_ else X
        return self.classifier.predict_proba(X)

    def expected_return(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict(X)

    def probability_positive(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(X)
        return proba[:, 1] if proba.shape[1] > 1 else proba.ravel()

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "regressor": self.regressor,
            "classifier": self.classifier,
            "feature_names": self.feature_names_,
        }, path)

    @classmethod
    def load(cls, path: Path | str) -> "LightGBMReturnModel":
        obj = joblib.load(path)
        m = cls()
        m.regressor = obj["regressor"]
        m.classifier = obj["classifier"]
        m.feature_names_ = obj.get("feature_names")
        return m
