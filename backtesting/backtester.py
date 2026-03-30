"""
Backtesting Engine: walk-forward, custos de transação, slippage, equity curve.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import (
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_TRANSACTION_COST_BPS,
    INITIAL_CAPITAL,
    WALK_FORWARD_TEST_DAYS,
    WALK_FORWARD_TRAIN_DAYS,
)

logger = logging.getLogger(__name__)


def run_walk_forward_backtest(
    prices: pd.Series,
    signals: pd.Series,
    initial_capital: float = INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    """
    Backtest simples: um ativo, sinal diário 1 / -1 / 0.
    prices: série de preços (index = data).
    signals: 1 long, -1 short, 0 cash.

    Returns:
        equity_curve, trades_log, drawdowns
    """
    prices = prices.dropna()
    signals = signals.reindex(prices.index).ffill().fillna(0)
    aligned = pd.DataFrame({"price": prices, "signal": signals}).dropna()
    if aligned.empty:
        return pd.Series(dtype=float), pd.DataFrame(), pd.Series(dtype=float)

    cost_mult = (transaction_cost_bps + slippage_bps) / 1e4
    position = 0.0
    capital = initial_capital
    equity = [capital]
    dates = [aligned.index[0]]
    trades = []

    for i in range(1, len(aligned)):
        prev_row = aligned.iloc[i - 1]
        row = aligned.iloc[i]
        prev_price, price = prev_row["price"], row["price"]
        target_signal = row["signal"]
        prev_signal = prev_row["signal"]

        # Retorno do ativo
        ret = (price - prev_price) / prev_price if prev_price else 0
        # P&L da posição atual
        capital *= 1 + position * ret
        # Custo de transação ao mudar posição
        if target_signal != prev_signal:
            trade_cost = capital * cost_mult
            capital -= trade_cost
            trades.append({
                "date": aligned.index[i],
                "from_signal": prev_signal,
                "to_signal": target_signal,
                "price": price,
                "cost": trade_cost,
            })
        # Nova posição: -1, 0 ou 1 (percentagem do capital)
        if target_signal == 1:
            position = 1.0
        elif target_signal == -1:
            position = -1.0
        else:
            position = 0.0

        equity.append(capital)
        dates.append(aligned.index[i])

    equity_curve = pd.Series(equity, index=dates)
    drawdowns = equity_curve / equity_curve.cummax() - 1.0
    trades_log = pd.DataFrame(trades) if trades else pd.DataFrame(columns=["date", "from_signal", "to_signal", "price", "cost"])
    return equity_curve, trades_log, drawdowns


def walk_forward_split(
    df: pd.DataFrame,
    train_days: int = WALK_FORWARD_TRAIN_DAYS,
    test_days: int = WALK_FORWARD_TEST_DAYS,
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """
    Gera splits walk-forward: (índice treino, índice teste) para cada janela.
    """
    index = df.index.sort_values()
    if len(index) < train_days + test_days:
        return []
    splits = []
    start = 0
    while start + train_days + test_days <= len(index):
        train_end = start + train_days
        test_end = train_end + test_days
        train_idx = index[start:train_end]
        test_idx = index[train_end:test_end]
        splits.append((train_idx, test_idx))
        start += test_days
    return splits
