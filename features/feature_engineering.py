"""
Feature Engineering: indicadores técnicos, volatilidade, momentum e targets.
Sem lookahead bias: apenas dados disponíveis até t.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import MA_WINDOWS, RETURN_HORIZONS, VOL_WINDOWS

logger = logging.getLogger(__name__)


def _ensure_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Garante colunas open, high, low, close, volume (nomes em minúsculas)."""
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    if "close" not in df.columns and len(df.columns) >= 1:
        df["close"] = df.iloc[:, 0]
    for c in ["open", "high", "low", "volume"]:
        if c not in df.columns:
            df[c] = df["close"] if c != "volume" else 0
    return df


def compute_returns(df: pd.DataFrame, horizons: list[int] | None = None) -> pd.DataFrame:
    """Retornos em múltiplos horizontes (evita lookahead: shift positivo)."""
    horizons = horizons or RETURN_HORIZONS
    df = df.copy()
    close = df["close"] if "close" in df.columns else df.iloc[:, 0]
    for h in horizons:
        df[f"return_{h}d"] = close.pct_change(h).shift(1)  # t-1 -> t-h
    return df


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """RSI (Relative Strength Index)."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(window, min_periods=1).mean()
    avg_loss = loss.rolling(window, min_periods=1).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan).fillna(1e-10)
    return 100 - (100 / (1 + rs))


def compute_macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line, histogram."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger(series: pd.Series, window: int = 20, num_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands: middle, upper, lower."""
    middle = series.rolling(window).mean()
    std = series.rolling(window).std().fillna(0)
    upper = middle + num_std * std
    lower = middle - num_std * std
    return middle, upper, lower


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def build_features_single_asset(
    df: pd.DataFrame,
    return_horizons: list[int] | None = None,
    ma_windows: list[int] | None = None,
    vol_windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    Constrói todas as features para um único ativo (série temporal).
    Targets são gerados com shift para evitar lookahead.
    """
    return_horizons = return_horizons or RETURN_HORIZONS
    ma_windows = ma_windows or MA_WINDOWS
    vol_windows = vol_windows or VOL_WINDOWS

    df = _ensure_ohlcv(df).copy()
    close = df["close"]

    # --- Returns (lagged) ---
    df = compute_returns(df, return_horizons)

    # --- RSI ---
    df["rsi"] = compute_rsi(close, 14)

    # --- MACD ---
    macd_line, signal_line, hist = compute_macd(close)
    df["macd"] = macd_line
    df["macd_signal"] = signal_line
    df["macd_hist"] = hist

    # --- Médias móveis e distância ---
    for w in ma_windows:
        ma = close.rolling(w).mean()
        df[f"ma_{w}"] = ma
        df[f"dist_ma_{w}"] = (close - ma) / ma.replace(0, np.nan)

    # --- Bollinger ---
    mid, upper, lower = compute_bollinger(close, 20)
    df["bb_mid"] = mid
    df["bb_upper"] = upper
    df["bb_lower"] = lower
    df["bb_width"] = (upper - lower) / mid.replace(0, np.nan)
    df["bb_position"] = (close - lower) / (upper - lower).replace(0, np.nan)

    # --- ATR (volatilidade) ---
    df["atr"] = compute_atr(df["high"], df["low"], close, 14)
    df["atr_pct"] = df["atr"] / close.replace(0, np.nan)

    # --- Volatilidade rolling ---
    log_ret = np.log(close / close.shift(1))
    for w in vol_windows:
        df[f"vol_{w}"] = log_ret.rolling(w).std()

    # --- Drawdown rolling ---
    rolling_max = close.rolling(252, min_periods=1).max()
    df["drawdown"] = (close - rolling_max) / rolling_max.replace(0, np.nan)

    # --- Targets (futuro conhecido apenas em backtest; shift para alinhar com features de t) ---
    for h in [5, 10]:
        df[f"future_return_{h}d"] = close.pct_change(h).shift(-h)  # retorno de t a t+h
        df[f"binary_up_{h}d"] = (df[f"future_return_{h}d"] > 0).astype(float)

    return df


def add_cross_sectional_features(
    features_dict: dict[str, pd.DataFrame],
    benchmark_ticker: str = "SPY",
) -> dict[str, pd.DataFrame]:
    """
    Adiciona features cross-sectional: rank de retorno, strength vs mercado.
    Requer que features_dict tenha já return_5d (e semelhantes) para cada ativo.
    """
    if benchmark_ticker not in features_dict or len(features_dict) < 2:
        return features_dict

    # Alinhar por data
    all_dates = None
    for ticker, df in features_dict.items():
        if all_dates is None:
            all_dates = df.index
        else:
            all_dates = all_dates.intersection(df.index)

    if all_dates is None or len(all_dates) < 20:
        return features_dict

    # Retorno 5d por ativo (alinhado)
    ret_5 = pd.DataFrame({t: features_dict[t]["return_5d"].reindex(all_dates).ffill()
                          for t in features_dict if "return_5d" in features_dict[t].columns})
    ret_5 = ret_5.dropna(how="all")
    if ret_5.empty:
        return features_dict

    # Rank cross-sectional (1 = melhor)
    rank_5 = ret_5.rank(axis=1, pct=True)
    bench_ret = features_dict[benchmark_ticker]["return_5d"].reindex(all_dates) if "return_5d" in features_dict[benchmark_ticker].columns else pd.Series(0.0, index=all_dates)

    bench_ret_aligned = bench_ret.reindex(all_dates).ffill()
    for ticker in features_dict:
        if ticker not in ret_5.columns:
            continue
        df = features_dict[ticker]
        df = df.reindex(all_dates)
        df["cross_section_rank_5d"] = rank_5[ticker]
        # Manter Series para alinhamento por índice (evita shapes diferentes após dropna)
        df["strength_vs_market_5d"] = ret_5[ticker] - bench_ret_aligned
        features_dict[ticker] = df

    return features_dict


def build_targets_for_trading(
    df: pd.DataFrame,
    horizon: int = 5,
) -> pd.DataFrame:
    """
    Garante colunas de target para decisão: future_return e binary_up.
    """
    if f"future_return_{horizon}d" in df.columns and f"binary_up_{horizon}d" in df.columns:
        return df
    close = df["close"] if "close" in df.columns else df.iloc[:, 0]
    df = df.copy()
    df[f"future_return_{horizon}d"] = close.pct_change(horizon).shift(-horizon)
    df[f"binary_up_{horizon}d"] = (df[f"future_return_{horizon}d"] > 0).astype(float)
    return df


def prepare_ml_dataset(
    features_df: pd.DataFrame,
    target_col: str = "binary_up_5d",
    horizon: int = 5,
    drop_na_target: bool = True,
    feature_columns: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepara X, y para ML. Remove colunas de target e datas futuras.
    """
    exclude = [
        "future_return_5d", "future_return_10d", "binary_up_5d", "binary_up_10d",
        "open", "high", "low", "close", "volume",
    ]
    if feature_columns is None:
        feature_columns = [c for c in features_df.columns if c not in exclude and features_df[c].dtype in ["float64", "int64"]]
    X = features_df[feature_columns].copy()
    if target_col not in features_df.columns:
        raise ValueError(f"Target '{target_col}' não encontrado.")
    y = features_df[target_col].copy()
    if drop_na_target:
        mask = y.notna()
        X = X.loc[mask]
        y = y.loc[mask]
    return X, y
