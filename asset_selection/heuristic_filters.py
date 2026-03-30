"""
Filtros heurísticos quantitativos: rejeitam ativos inadequados antes do ML.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Limiares dos filtros
MIN_ANNUAL_VOLATILITY = 0.15   # 15%
MIN_TREND_STRENGTH = 0.0
MIN_ABS_DRAWDOWN = 0.20        # rejeitar se max_drawdown > -20% (pouco movimento)
MIN_AUTOCORRELATION = 0.0

# Liquidez mínima por sufixo de bolsa (volume em USD/EUR conforme o caso)
# Portugal (.LS): sem limite mínimo de volume; demais bolsas mantêm limiar
LIQUIDITY_THRESHOLD = {
    ".LS": 0,            # Portugal (Euronext Lisbon) — sem limite mínimo
    ".MC": 3_000_000,    # €3M para Espanha (BME)
    ".PA": 5_000_000,    # €5M para França (Euronext Paris)
    "default": 5_000_000,
}


def apply_heuristic_filters(asset_profiles: dict[str, dict]) -> dict[str, Any]:
    """
    Aplica filtros heurísticos a todos os ativos com perfil.

    Returns:
        {
            "selected": {ticker: profile},
            "rejected": {ticker: reason_string}
        }
    """
    selected = {}
    rejected = {}

    for ticker, profile in asset_profiles.items():
        reason = _check_filters(profile, ticker)
        if reason is None:
            selected[ticker] = profile
        else:
            rejected[ticker] = reason
            logger.info("Asset [%s] Rejected. Reason: %s", ticker, reason)
            print(f"  Asset [{ticker}] Rejected (heuristic). Reason: {reason}")

    return {"selected": selected, "rejected": rejected}


def _liquidity_threshold_for_ticker(ticker: str) -> int:
    """Devolve o limiar de liquidez (em USD/EUR) conforme o sufixo do ticker."""
    for suffix, threshold in LIQUIDITY_THRESHOLD.items():
        if suffix == "default":
            continue
        if ticker.upper().endswith(suffix.upper()):
            return threshold
    return LIQUIDITY_THRESHOLD["default"]


def _check_filters(profile: dict, ticker: str = "") -> str | None:
    """Retorna None se passar todos os filtros, senão string com o motivo da rejeição."""
    vol = profile.get("annual_volatility", 0) or 0
    if vol < MIN_ANNUAL_VOLATILITY:
        return f"volatilidade insuficiente ({vol*100:.1f}% < {MIN_ANNUAL_VOLATILITY*100:.0f}%)"

    dollar_vol = profile.get("dollar_volume_avg", 0) or 0
    min_vol = _liquidity_threshold_for_ticker(ticker)
    # Só rejeitar se tivermos dados de volume e forem insuficientes (evitar rejeitar por dados em falta)
    if dollar_vol > 0 and dollar_vol < min_vol:
        return f"liquidez insuficiente (${dollar_vol/1e6:.2f}M < ${min_vol/1e6:.0f}M)"

    trend = profile.get("trend_strength", -1)
    if trend is not None and np.isfinite(trend) and trend < MIN_TREND_STRENGTH:
        return f"tendência negativa (trend_strength={trend:.3f})"

    # Ativos que nunca caem muito → pouca oportunidade
    max_dd = profile.get("max_drawdown", 0)
    if max_dd is not None and np.isfinite(max_dd) and max_dd > -MIN_ABS_DRAWDOWN:  # ex: -0.10 > -0.20 → rejeitar
        return f"movimento insuficiente (max_drawdown={max_dd*100:.1f}% > -{MIN_ABS_DRAWDOWN*100:.0f}%)"

    # DESACTIVADO: Para estratégia Trend Following, autocorrelação negativa de curto prazo é comum (ruído)
    # e rejeitar por isso exclui ações de momentum (ex: NVDA, MSFT, AMZN). Usar apenas como penalização no score se necessário.
    # autocorr = profile.get("autocorrelation_returns", -1)
    # if autocorr is not None and autocorr < MIN_AUTOCORRELATION:
    #     return f"autocorrelação negativa ({autocorr:.3f})"

    return None


def _normalize_0_1(series: list[float] | np.ndarray) -> np.ndarray:
    """Normaliza valores para [0, 1] por min-max. Se todos iguais, retorna 0.5."""
    arr = np.asarray(series, dtype=float)
    mn, mx = np.nanmin(arr), np.nanmax(arr)
    if mx - mn <= 1e-12:
        return np.full_like(arr, 0.5)
    return np.clip((arr - mn) / (mx - mn), 0, 1)


def compute_hybrid_score(
    asset_profile: dict,
    quick_backtest_metrics: dict,
    all_profiles: list[dict] | None = None,
    all_backtest_metrics: list[dict] | None = None,
) -> float:
    """
    Score híbrido combinando perfil e backtest rápido.
    score = 0.4 * norm_sharpe + 0.2 * norm_volatility + 0.2 * norm_trend_strength + 0.2 * norm_momentum_score

    Se all_* forem fornecidos, a normalização é feita no conjunto; senão, normalização local.
    """
    sharpe = quick_backtest_metrics.get("sharpe", 0) or 0
    vol = asset_profile.get("annual_volatility", 0) or 0
    trend = asset_profile.get("trend_strength", 0) or 0
    momentum = asset_profile.get("momentum_persistence", 0) or 0

    if all_profiles is not None and all_backtest_metrics is not None and len(all_profiles) == len(all_backtest_metrics):
        sharpes = [m.get("sharpe", 0) or 0 for m in all_backtest_metrics]
        vols = [p.get("annual_volatility", 0) or 0 for p in all_profiles]
        trends = [p.get("trend_strength", 0) or 0 for p in all_profiles]
        momentums = [p.get("momentum_persistence", 0) or 0 for p in all_profiles]
        n_sharpe = _normalize_0_1(sharpes)
        n_vol = _normalize_0_1(vols)
        n_trend = _normalize_0_1(trends)
        n_momentum = _normalize_0_1(momentums)
        # Encontrar índice do asset atual (por ordem de chamada; caller deve passar listas paralelas)
        idx = next((i for i, p in enumerate(all_profiles) if p is asset_profile or (p.get("annual_volatility") == vol and p.get("trend_strength") == trend)), 0)
        if idx >= len(n_sharpe):
            idx = 0
        norm_sharpe = float(n_sharpe[min(idx, len(n_sharpe) - 1)])
        norm_vol = float(n_vol[min(idx, len(n_vol) - 1)])
        norm_trend = float(n_trend[min(idx, len(n_trend) - 1)])
        norm_momentum = float(n_momentum[min(idx, len(n_momentum) - 1)])
    else:
        norm_sharpe = np.clip((sharpe + 1) / 3, 0, 1)
        norm_vol = np.clip(vol / 0.5, 0, 1)
        norm_trend = np.clip((trend + 0.5) / 1.0, 0, 1)
        norm_momentum = np.clip((momentum + 0.5) / 1.0, 0, 1)

    score = 0.4 * norm_sharpe + 0.2 * norm_vol + 0.2 * norm_trend + 0.2 * norm_momentum
    return float(np.clip(score, 0, 1))


def compute_hybrid_scores_batch(
    tickers: list[str],
    profiles_dict: dict[str, dict],
    quick_scores_dict: dict[str, dict],
) -> dict[str, float]:
    """Calcula score híbrido para cada ativo, com normalização no conjunto. Retorna {ticker: score}."""
    all_profiles = [profiles_dict[t] for t in tickers]
    all_metrics = [quick_scores_dict[t] for t in tickers]
    scores = {}
    for i, t in enumerate(tickers):
        p = profiles_dict.get(t, {})
        m = quick_scores_dict.get(t, {})
        n_sharpe = _normalize_0_1([x.get("sharpe", 0) or 0 for x in all_metrics])
        n_vol = _normalize_0_1([x.get("annual_volatility", 0) or 0 for x in all_profiles])
        n_trend = _normalize_0_1([x.get("trend_strength", 0) or 0 for x in all_profiles])
        n_mom = _normalize_0_1([x.get("momentum_persistence", 0) or 0 for x in all_profiles])
        s = 0.4 * n_sharpe[i] + 0.2 * n_vol[i] + 0.2 * n_trend[i] + 0.2 * n_mom[i]
        scores[t] = float(np.clip(s, 0, 1))
    return scores
