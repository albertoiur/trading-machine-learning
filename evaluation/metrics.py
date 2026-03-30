"""
Performance Evaluation: métricas financeiras e gráficos.
CAGR, Sharpe, Sortino, Max Drawdown, Win Rate, Profit Factor, Calmar.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_returns_from_equity(equity: pd.Series) -> pd.Series:
    """Retornos diários a partir da curva de equity."""
    return equity.pct_change().dropna()


def cagr(equity: pd.Series, periods_per_year: float = 252) -> float:
    """Compound Annual Growth Rate."""
    if len(equity) < 2:
        return 0.0
    total_return = equity.iloc[-1] / equity.iloc[0]
    n_years = (equity.index[-1] - equity.index[0]).days / 365.25
    if n_years <= 0:
        return 0.0
    return (total_return ** (1 / n_years) - 1) * 100


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0, periods_per_year: float = 252) -> float:
    """Sharpe ratio anualizado."""
    if returns.empty or returns.std() == 0:
        return 0.0
    excess = returns - risk_free / periods_per_year
    return np.sqrt(periods_per_year) * excess.mean() / excess.std()


def sortino_ratio(returns: pd.Series, risk_free: float = 0.0, periods_per_year: float = 252) -> float:
    """Sortino ratio (desvio negativo)."""
    if returns.empty:
        return 0.0
    excess = returns - risk_free / periods_per_year
    neg = returns[returns < 0]
    if len(neg) == 0 or neg.std() == 0:
        return sharpe_ratio(returns, risk_free, periods_per_year)
    return np.sqrt(periods_per_year) * excess.mean() / neg.std()


def max_drawdown(equity: pd.Series) -> float:
    """Max drawdown em percentagem."""
    if equity.empty:
        return 0.0
    cummax = equity.cummax()
    dd = (equity - cummax) / cummax.replace(0, np.nan)
    return dd.min() * 100


def win_rate(trades_pnl: pd.Series) -> float:
    """Percentagem de trades com PnL > 0."""
    if trades_pnl.empty:
        return 0.0
    return (trades_pnl > 0).mean() * 100


def profit_factor(trades_pnl: pd.Series) -> float:
    """Soma ganhos / soma perdas (em valor absoluto)."""
    gains = trades_pnl[trades_pnl > 0].sum()
    losses = -trades_pnl[trades_pnl < 0].sum()
    if losses == 0:
        return 10.0 if gains > 0 else 0.0
    return gains / losses


def calmar_ratio(equity: pd.Series, periods_per_year: float = 252) -> float:
    """CAGR / |Max Drawdown| (anual)."""
    c = cagr(equity, periods_per_year) / 100
    md = max_drawdown(equity) / 100
    if md == 0:
        return 0.0
    return c / abs(md)


def evaluate_performance(
    equity_curve: pd.Series,
    trades_log: Optional[pd.DataFrame] = None,
) -> dict[str, float]:
    """Calcula todas as métricas e devolve dicionário."""
    returns = compute_returns_from_equity(equity_curve)
    metrics = {
        "CAGR (%)": cagr(equity_curve),
        "Sharpe Ratio": sharpe_ratio(returns),
        "Sortino Ratio": sortino_ratio(returns),
        "Max Drawdown (%)": max_drawdown(equity_curve),
        "Calmar Ratio": calmar_ratio(equity_curve),
    }
    if trades_log is not None and "cost" in trades_log.columns and len(trades_log) > 0:
        # Aproximar PnL por trade (simplificado: custos como proxy de atividade)
        metrics["N_Trades"] = len(trades_log)
    return metrics


def plot_equity_drawdown(
    equity_curve: pd.Series,
    drawdowns: pd.Series,
    save_path: Optional[Path | str] = None,
) -> None:
    """Gráfico: equity curve e drawdown."""
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    ax1.plot(equity_curve.index, equity_curve.values, color="steelblue")
    ax1.set_ylabel("Equity")
    ax1.set_title("Curva de Equity")
    ax1.grid(True, alpha=0.3)
    ax2.fill_between(drawdowns.index, drawdowns.values * 100, 0, color="coral", alpha=0.7)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_title("Drawdown")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Gráfico guardado: %s", save_path)
    plt.close()


def plot_returns_distribution(returns: pd.Series, save_path: Optional[Path | str] = None) -> None:
    """Histograma da distribuição de retornos."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(returns.dropna(), bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="black", linestyle="--")
    ax.set_xlabel("Retorno diário")
    ax.set_ylabel("Frequência")
    ax.set_title("Distribuição dos Retornos")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.close()
