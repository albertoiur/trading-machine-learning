"""
Asset Profiler: características estatísticas por ativo (tendência, volatilidade, risco, liquidez).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _ensure_close(price_df: pd.DataFrame) -> pd.Series:
    """Extrai série de preço de fecho."""
    df = price_df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    if "close" in df.columns:
        return df["close"].dropna()
    return df.iloc[:, 0].dropna()


def profile_asset(price_df: pd.DataFrame) -> dict[str, Any]:
    """
    Calcula métricas estatísticas por ativo para uso no ranking.

    Args:
        price_df: DataFrame OHLCV (ou pelo menos close).

    Returns:
        Dicionário com annual_return, volatility, trend_strength, momentum_score, etc.
    """
    df = price_df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    close = _ensure_close(df)
    if len(close) < 60:
        return _empty_profile()

    returns = close.pct_change().dropna()
    if returns.empty:
        return _empty_profile()

    # --- Tendência ---
    total_return = (close.iloc[-1] / close.iloc[0]) - 1
    n_years = (close.index[-1] - close.index[0]).days / 365.25 or 1
    annual_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0.0

    # Regressão linear nos preços normalizados (slope = trend strength)
    # Evitar NaN/Inf e -0.0: tratar dados insuficientes e normalização.
    trend_strength = 0.0
    try:
        x = np.arange(len(close), dtype=float)
        y = np.asarray(close.values, dtype=float)
        if np.any(np.isnan(y)):
            y = np.nan_to_num(y, nan=np.nanmean(y), posinf=0.0, neginf=0.0)
        y_std = np.nanstd(y)
        if np.isfinite(y_std) and y_std > 1e-12:
            y_norm = (y - np.nanmean(y)) / (y_std + 1e-10)
            slope = np.polyfit(x, y_norm, 1)[0]
            if np.isfinite(slope):
                trend_strength = float(slope) * (252.0 / max(len(close), 1))
                if not np.isfinite(trend_strength):
                    trend_strength = 0.0
    except (ValueError, TypeError, ZeroDivisionError):
        trend_strength = 0.0
    # Sempre normalizar valores quase zero para 0.0 (evita -0.000 e rejeições por trend_strength=-1e-15)
    if abs(trend_strength) < 1e-9:
        trend_strength = 0.0

    # Percentagem de meses positivos
    close_m = close.resample("ME").last().dropna()
    monthly_ret = close_m.pct_change().dropna()
    percent_positive_months = (monthly_ret > 0).mean() * 100 if len(monthly_ret) > 0 else 50.0

    # --- Volatilidade ---
    annual_volatility = returns.std() * np.sqrt(252) if len(returns) > 1 else 0.0
    vol_rolling = returns.rolling(20).std().dropna()
    volatility_of_volatility = vol_rolling.std() * np.sqrt(252) if len(vol_rolling) > 10 else 0.0

    # ATR médio (se OHLC disponível)
    if all(c in df.columns for c in ["high", "low", "close"]):
        prev_close = df["close"].shift(1)
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr_mean = tr.rolling(14).mean().mean() / close.mean() if close.mean() else 0
    else:
        atr_mean = annual_volatility / np.sqrt(252)

    # --- Comportamento técnico ---
    autocorr = returns.autocorr(lag=1) if len(returns) > 2 else 0.0
    # Mean reversion: autocorr negativo sugere reversão
    mean_reversion_score = -autocorr if not np.isnan(autocorr) else 0.0
    # Momentum persistence: autocorr positivo em retornos 5d
    ret_5 = close.pct_change(5).dropna()
    autocorr_5 = ret_5.autocorr(lag=1) if len(ret_5) > 2 else 0.0
    momentum_persistence = autocorr_5 if not np.isnan(autocorr_5) else 0.0

    # --- Liquidez (aproximação) ---
    if "volume" in df.columns:
        vol_series = df["volume"].reindex(close.index).ffill()
        average_volume = vol_series.mean()
        dollar_volume_avg = (vol_series * close).mean()
    else:
        average_volume = 0.0
        dollar_volume_avg = 0.0

    # --- Risco ---
    cummax = close.cummax()
    drawdown = (close - cummax) / cummax.replace(0, np.nan)
    max_drawdown = drawdown.min()
    skewness = returns.skew() if len(returns) > 2 else 0.0
    kurtosis = returns.kurtosis() if len(returns) > 3 else 0.0

    # Garantir trend_strength como float válido (evitar NaN / -0.0 na formatação)
    if not np.isfinite(trend_strength) or abs(trend_strength) < 1e-9:
        trend_strength = 0.0

    return {
        "annual_return": float(annual_return),
        "annual_volatility": float(annual_volatility),
        "trend_strength": float(trend_strength),
        "percent_positive_months": float(percent_positive_months),
        "volatility_of_volatility": float(volatility_of_volatility),
        "atr_mean_pct": float(atr_mean * 100) if np.isfinite(atr_mean) else 0.0,
        "autocorrelation_returns": float(autocorr) if not np.isnan(autocorr) else 0.0,
        "mean_reversion_score": float(mean_reversion_score),
        "momentum_persistence": float(momentum_persistence),
        "average_volume": float(average_volume),
        "dollar_volume_avg": float(dollar_volume_avg),
        "max_drawdown": float(max_drawdown) if np.isfinite(max_drawdown) else 0.0,
        "skewness": float(skewness) if np.isfinite(skewness) else 0.0,
        "kurtosis": float(kurtosis) if np.isfinite(kurtosis) else 0.0,
    }


def _empty_profile() -> dict[str, Any]:
    """Perfil vazio quando dados insuficientes."""
    return {
        "annual_return": 0.0,
        "annual_volatility": 0.0,
        "trend_strength": 0.0,
        "percent_positive_months": 50.0,
        "volatility_of_volatility": 0.0,
        "atr_mean_pct": 0.0,
        "autocorrelation_returns": 0.0,
        "mean_reversion_score": 0.0,
        "momentum_persistence": 0.0,
        "average_volume": 0.0,
        "dollar_volume_avg": 0.0,
        "max_drawdown": 0.0,
        "skewness": 0.0,
        "kurtosis": 0.0,
    }
