"""
Regime Detection: Hidden Markov Model sobre retornos e volatilidade (ex: SPY).
Output: regime por dia (bull / bear / sideways / high_vol).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def fit_regime_model(
    returns: pd.Series,
    volatility: Optional[pd.Series] = None,
    n_regimes: int = 4,
    random_state: int = 42,
) -> object:
    """
    Ajusta um HMM Gaussiano aos dados (returns e opcionalmente volatilidade).
    Retorna o modelo fitted do hmmlearn.
    """
    try:
        from hmmlearn import hmm
    except ImportError:
        raise ImportError("Instale hmmlearn: pip install hmmlearn")

    X = returns.to_frame("returns")
    if volatility is not None:
        X["vol"] = volatility.reindex(returns.index).ffill().bfill()
    X = X.dropna()
    if len(X) < 100:
        logger.warning("Poucos dados para HMM; a usar 3 regimes.")
        n_regimes = min(3, n_regimes)
    X = (X - X.mean()) / X.std().replace(0, 1)

    model = hmm.GaussianHMM(n_components=n_regimes, covariance_type="full", random_state=random_state, n_iter=100)
    model.fit(X.values)
    return model


def predict_regimes(
    model: object,
    returns: pd.Series,
    volatility: Optional[pd.Series] = None,
) -> np.ndarray:
    """Prediz o regime por observação (array de inteiros)."""
    X = returns.to_frame("returns")
    if volatility is not None:
        X["vol"] = volatility.reindex(returns.index).ffill().bfill()
    X = X.ffill().bfill().fillna(0)
    if hasattr(model, "predict"):
        return model.predict(X.values)
    return np.zeros(len(X), dtype=int)


def _label_regimes(
    returns: pd.Series,
    regimes: np.ndarray,
    n_regimes: int,
) -> pd.Series:
    """
    Atribui labels interpretáveis (bull/bear/sideways/high_vol) com base
    na média de retorno por regime e na volatilidade.
    """
    df = pd.DataFrame({"return": returns.values, "regime": regimes}, index=returns.index)
    mean_ret = df.groupby("regime")["return"].mean()
    # Ordenar regimes por retorno médio: maior = bull, menor = bear
    order = mean_ret.sort_values(ascending=False).index.tolist()
    labels = ["bull", "bear", "sideways", "high_vol"][:n_regimes]
    if n_regimes == 3:
        labels = ["bull", "bear", "sideways"]
    mapping = {r: labels[i] for i, r in enumerate(order)}
    return df["regime"].map(mapping)


def add_regime_feature(
    prices_or_returns: pd.Series,
    volatility: Optional[pd.Series] = None,
    n_regimes: int = 4,
    model: Optional[object] = None,
) -> tuple[pd.Series, object]:
    """
    Adiciona coluna de regime a uma série. Se prices_or_returns for preços, converte em returns.

    Returns:
        (series de regimes com index alinhado, modelo fitted)
    """
    if prices_or_returns.diff().abs().max() > 10:
        # Parece preços
        returns = prices_or_returns.pct_change().dropna()
    else:
        returns = prices_or_returns.dropna()
    if volatility is None:
        volatility = returns.rolling(20).std()
    vol = volatility.reindex(returns.index).ffill().bfill()
    if model is None:
        model = fit_regime_model(returns, vol, n_regimes=n_regimes)
    regimes = predict_regimes(model, returns, vol)
    labels = _label_regimes(returns, regimes, n_regimes)
    return labels, model
