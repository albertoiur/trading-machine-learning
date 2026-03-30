"""
Ensemble / Stacking: combina previsões de vários modelos e gera sinal final (LONG/SHORT/CASH).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import THRESHOLD_BUY, THRESHOLD_SELL

logger = logging.getLogger(__name__)


def compute_final_signal_score(
    prob_positive: np.ndarray,
    expected_return: Optional[np.ndarray] = None,
    regime_bull_weight: Optional[np.ndarray] = None,
    volatility_score: Optional[np.ndarray] = None,
    weights: Optional[dict[str, float]] = None,
) -> np.ndarray:
    """
    Combina scores num único score em [0, 1].
    Acima de threshold_buy = long, abaixo de threshold_sell = short, entre = cash.
    """
    weights = weights or {
        "prob": 0.5,
        "return": 0.2,
        "regime": 0.2,
        "vol": 0.1,
    }
    n = len(prob_positive)
    score = np.clip(prob_positive, 0, 1).astype(float) * weights.get("prob", 0.5)

    if expected_return is not None and len(expected_return) == n:
        # Normalizar return para [0,1] por percentis
        er = np.nan_to_num(expected_return, nan=0)
        p5, p95 = np.nanpercentile(er, 5), np.nanpercentile(er, 95)
        if p95 > p5:
            ret_norm = (er - p5) / (p95 - p5)
        else:
            ret_norm = 0.5 * np.ones(n)
        score += np.clip(ret_norm, 0, 1) * weights.get("return", 0.2)

    if regime_bull_weight is not None and len(regime_bull_weight) == n:
        score += np.clip(np.nan_to_num(regime_bull_weight, nan=0.5), 0, 1) * weights.get("regime", 0.2)

    if volatility_score is not None and len(volatility_score) == n:
        score += np.clip(np.nan_to_num(volatility_score, nan=0.5), 0, 1) * weights.get("vol", 0.1)

    # Normalizar para somar 1 se usarmos menos componentes
    total_w = sum(v for k, v in weights.items() if (k == "prob" and prob_positive is not None) or (k == "return" and expected_return is not None) or (k == "regime" and regime_bull_weight is not None) or (k == "vol" and volatility_score is not None))
    if total_w > 0:
        score = score / total_w
    return np.clip(score, 0, 1)


def score_to_signal(
    score: np.ndarray,
    threshold_buy: float = THRESHOLD_BUY,
    threshold_sell: float = THRESHOLD_SELL,
) -> np.ndarray:
    """
    Converte score em decisão: 1 = LONG, -1 = SHORT, 0 = CASH.
    """
    signal = np.zeros(len(score))
    signal[score >= threshold_buy] = 1
    signal[score <= threshold_sell] = -1
    return signal


def regime_to_bull_weight(regime_labels: np.ndarray) -> np.ndarray:
    """Mapeia labels de regime para peso bull (0-1)."""
    out = np.ones(len(regime_labels)) * 0.5
    if regime_labels.dtype == object or regime_labels.dtype.kind == "U":
        out[np.array(regime_labels) == "bull"] = 1.0
        out[np.array(regime_labels) == "bear"] = 0.0
        out[np.array(regime_labels) == "high_vol"] = 0.3
    return out
