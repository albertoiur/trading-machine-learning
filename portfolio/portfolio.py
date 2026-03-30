"""
Portfolio Management: equal weight, volatility targeting, max positions, risk per trade.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def equal_weight(n_assets: int, signal: Optional[np.ndarray] = None) -> np.ndarray:
    """Pesos iguais (1/n) por ativo. Se signal fornecido, só ativos com sinal não-zero."""
    if signal is not None:
        active = np.where(signal != 0)[0]
        n = len(active) or 1
        w = np.zeros(n_assets)
        if len(active) > 0:
            w[active] = 1.0 / n
        return w
    return np.ones(n_assets) / n_assets


def volatility_targeting_weights(
    returns: pd.DataFrame,
    target_vol: float = 0.15,
    lookback: int = 20,
) -> pd.DataFrame:
    """
    Ajusta pesos para atingir volatilidade alvo (anual).
    returns: DataFrame (datas x ativos).
    """
    vol = returns.rolling(lookback).std() * np.sqrt(252)
    vol = vol.replace(0, np.nan)
    weights = target_vol / vol
    weights = weights.clip(upper=2.0)
    row_sum = weights.sum(axis=1)
    weights = weights.div(row_sum, axis=0)
    return weights.fillna(0)


def max_positions(signal: np.ndarray, weights: np.ndarray, max_n: int) -> np.ndarray:
    """Limita a max_n posições: mantém as top max_n por |weight|."""
    if len(signal) <= max_n:
        return weights
    idx = np.argsort(np.abs(weights))[::-1][:max_n]
    out = np.zeros_like(weights)
    out[idx] = weights[idx]
    return out


def risk_per_trade(
    weights: np.ndarray,
    volatility: np.ndarray,
    max_risk_per_trade: float = 0.02,
) -> np.ndarray:
    """Escala pesos para que risco por ativo não exceda max_risk_per_trade (ex: 2%)."""
    vol = np.maximum(volatility, 1e-8)
    risk = np.abs(weights) * vol
    scale = np.minimum(1.0, max_risk_per_trade / risk)
    return weights * scale
