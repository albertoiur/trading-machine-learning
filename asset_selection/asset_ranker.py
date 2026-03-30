"""
Asset Ranker: backtest rápido por ativo (edge estimation) e modelo de ranking (LightGBM).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from backtesting.backtester import run_walk_forward_backtest
from evaluation.metrics import (
    sharpe_ratio,
    compute_returns_from_equity,
    profit_factor,
    max_drawdown as max_drawdown_pct,
    cagr,
)

logger = logging.getLogger(__name__)


def quick_backtest_score(asset_data: dict[str, Any]) -> dict[str, float]:
    """
    Backtest simplificado para medir edge da estratégia no ativo.
    Usa sinal de momentum simples (retorno 5d) sem treino de ML.

    Args:
        asset_data: dict com "prices" (pd.Series) e opcionalmente "returns_5d" (pd.Series).
                    Se "returns_5d" não existir, é calculado a partir de prices.

    Returns:
        sharpe, win_rate, avg_trade_return, profit_factor
    """
    prices = asset_data.get("prices")
    if prices is None or len(prices.dropna()) < 60:
        return {
            "sharpe": 0.0, "win_rate": 0.0, "avg_trade_return": 0.0, "profit_factor": 0.0,
            "total_return": 0.0, "max_drawdown": 1.0, "cagr_pct": -100.0,
        }

    prices = prices.dropna()
    if len(prices) < 60:
        return {
            "sharpe": 0.0, "win_rate": 0.0, "avg_trade_return": 0.0, "profit_factor": 0.0,
            "total_return": 0.0, "max_drawdown": 1.0, "cagr_pct": -100.0,
        }
    if "returns_5d" in asset_data:
        ret_5 = asset_data["returns_5d"].reindex(prices.index).ffill()
    else:
        ret_5 = prices.pct_change(5).shift(1)

    # Sinal simples: long se ret_5 > 0, short se ret_5 < 0, senão cash
    signal = np.where(ret_5 > 0, 1, np.where(ret_5 < 0, -1, 0))
    signal_series = pd.Series(signal, index=prices.index).ffill().fillna(0)

    equity_curve, trades_log, _ = run_walk_forward_backtest(prices, signal_series)
    if equity_curve.empty or len(equity_curve) < 2:
        return {
            "sharpe": 0.0, "win_rate": 0.0, "avg_trade_return": 0.0, "profit_factor": 0.0,
            "total_return": 0.0, "max_drawdown": 1.0, "cagr_pct": -100.0,
        }

    returns = compute_returns_from_equity(equity_curve)
    sharpe = sharpe_ratio(returns)
    win_rate_pct = (returns > 0).mean() * 100 if len(returns) > 0 else 0.0
    avg_ret = returns.mean() * 252 if len(returns) > 0 else 0.0  # anualizado
    pf = profit_factor(returns)
    total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1)
    max_dd_pct = max_drawdown_pct(equity_curve)  # e.g. -25 for -25%
    max_drawdown = float(abs(max_dd_pct) / 100)  # positive decimal, e.g. 0.25
    cagr_pct = cagr(equity_curve)  # returns CAGR in percentage (e.g. 5.5 for 5.5%)

    return {
        "sharpe": float(sharpe),
        "win_rate": float(win_rate_pct),
        "avg_trade_return": float(avg_ret),
        "profit_factor": float(pf),
        "total_return": total_return,
        "max_drawdown": max_drawdown,
        "cagr_pct": float(cagr_pct),
    }


class AssetRankingModel:
    """
    Modelo de ML para prever expected strategy performance por ativo.
    Treina com features do profiler (e opcionalmente quick backtest) e target = sharpe do quick backtest.
    """

    def __init__(self, n_estimators: int = 100, max_depth: int = 4, random_state: int = 42):
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError("Instale lightgbm: pip install lightgbm")
        self.lgb = lgb
        self.model = None
        self.feature_names_: Optional[list[str]] = None
        self.params = {
            "objective": "regression",
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": 0.05,
            "random_state": random_state,
            "verbosity": -1,
        }

    def train(self, asset_feature_table: pd.DataFrame) -> None:
        """
        Treina o modelo. asset_feature_table deve ter:
        - índice = ticker (ou coluna 'ticker')
        - colunas de features (profiler + opcionalmente quick backtest)
        - coluna 'future_sharpe_estimate' ou 'sharpe' como target
        """
        df = asset_feature_table.copy()
        if "ticker" in df.columns:
            df = df.set_index("ticker")
        target_col = "future_sharpe_estimate" if "future_sharpe_estimate" in df.columns else "sharpe"
        if target_col not in df.columns:
            raise ValueError("asset_feature_table deve conter 'sharpe' ou 'future_sharpe_estimate' como target.")

        exclude = [target_col, "ticker", "win_rate", "avg_trade_return", "profit_factor"]
        self.feature_names_ = [c for c in df.columns if c not in exclude and df[c].dtype in ["float64", "int64"]]
        if not self.feature_names_:
            self.feature_names_ = [c for c in df.columns if c not in exclude]

        X = df[self.feature_names_].fillna(0)
        y = df[target_col]
        self.model = self.lgb.LGBMRegressor(**self.params)
        self.model.fit(X, y)
        logger.info("AssetRankingModel treinado com %d ativos, %d features.", len(X), len(self.feature_names_))

    def predict_score(self, asset_features: pd.DataFrame | dict) -> np.ndarray | float:
        """Prevé score (expected sharpe) para um ou mais ativos."""
        if self.model is None:
            raise RuntimeError("Modelo não treinado.")
        if isinstance(asset_features, dict):
            asset_features = pd.DataFrame([asset_features])
        X = asset_features[self.feature_names_].fillna(0) if self.feature_names_ else asset_features.fillna(0)
        return self.model.predict(X)

    def rank_assets(self, asset_list: list[dict] | pd.DataFrame) -> pd.Series:
        """
        Ordena ativos por score previsto (maior = melhor).
        asset_list: lista de dicts com features por ativo, ou DataFrame (linhas = ativos).
        """
        if isinstance(asset_list, list):
            df = pd.DataFrame(asset_list)
        else:
            df = asset_list.copy()
        scores = self.predict_score(df)
        return pd.Series(scores, index=df.index).sort_values(ascending=False)
