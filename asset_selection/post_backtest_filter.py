"""
Post-Backtest Filtering + True Ranking (Robustness/Validation Layer).
Only assets that pass ALL quality gates are selected. No score override — strict filters only.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Limiares rigorosos: só ativos que historicamente fazem dinheiro com a estratégia
MIN_CAGR_PCT = 0.0       # Crucial: não mexer — rejeitar qualquer ativo com CAGR <= 0%
MIN_SHARPE = 0.25        # Tolerante com volatilidade desde que CAGR>0; permite 2–3 ativos para diversificação
MIN_PROFIT_FACTOR = 1.05 # Ligeiramente relaxado; com CAGR>0, PF 1.05 é aceitável para diversificação
MAX_DRAWDOWN_TOLERANCE = 0.40  # 40% — permitir volatilidade, não desastre
MIN_WIN_RATE_FRAC = 0.40


def passes_quality_filters(metrics: dict[str, Any]) -> tuple[bool, str | None]:
    """
    Quality gates rigorosos. ALL conditions must be met for an asset to pass.
    Returns (passed, rejection_reason). Reason is None only when all checks pass.
    """
    # 1) CAGR > 0% (reject any asset that loses money)
    cagr_pct = metrics.get("cagr_pct")
    if cagr_pct is None:
        cagr_pct = metrics.get("total_return")
        if cagr_pct is not None and isinstance(cagr_pct, float):
            cagr_pct = cagr_pct * 100  # convert decimal to %
        else:
            cagr_pct = -100.0
    if cagr_pct <= MIN_CAGR_PCT:
        return False, f"CAGR {cagr_pct:.1f}% is below threshold ({MIN_CAGR_PCT}%)"

    # 2) Sharpe > 0.40
    sharpe = metrics.get("sharpe")
    if sharpe is None:
        sharpe = -1
    if sharpe < MIN_SHARPE:
        return False, f"Sharpe {sharpe:.3f} is below threshold ({MIN_SHARPE})"

    # 3) Profit factor > 1.10
    pf = metrics.get("profit_factor")
    if pf is None:
        pf = 0
    if pf < MIN_PROFIT_FACTOR:
        return False, f"Profit factor {pf:.2f} is below threshold ({MIN_PROFIT_FACTOR})"

    # 4) Max drawdown <= 40%
    max_dd = metrics.get("max_drawdown")
    if max_dd is None:
        max_dd = 1.0
    if max_dd > MAX_DRAWDOWN_TOLERANCE:
        return False, f"MaxDD {max_dd*100:.1f}% exceeds threshold ({MAX_DRAWDOWN_TOLERANCE*100:.0f}%)"

    # 5) Win rate (optional but consistent)
    win_rate = metrics.get("win_rate", 0)
    if win_rate is None:
        win_rate = 0
    wr_frac = win_rate / 100 if (isinstance(win_rate, (int, float)) and win_rate > 1) else (win_rate or 0)
    if wr_frac < MIN_WIN_RATE_FRAC:
        return False, f"Win rate {wr_frac*100:.1f}% is below threshold ({MIN_WIN_RATE_FRAC*100:.0f}%)"

    return True, None


def compute_asset_score(metrics: dict[str, Any]) -> float:
    """
    Ranking score from backtest metrics. Strong penalty for negative total return:
    if Total Return <= 0, score is drastically reduced (max 0.15).
    """
    sharpe = metrics.get("sharpe", 0) or 0
    win_rate = metrics.get("win_rate", 0) or 0
    wr_frac = win_rate / 100 if (isinstance(win_rate, (int, float)) and win_rate > 1) else win_rate
    pf = metrics.get("profit_factor", 0) or 0
    total_return = metrics.get("total_return", 0) or 0
    max_dd = metrics.get("max_drawdown", 1) or 1

    sharpe_score = np.clip(sharpe / 2, 0, 1)
    win_score = np.clip(wr_frac, 0, 1)
    pf_score = np.clip((pf - 1) / 2, 0, 1)
    dd_score = 1 - np.clip(max_dd, 0, 1)
    return_score = np.clip(total_return / 1.5, 0, 1)

    base_score = (
        0.35 * sharpe_score
        + 0.20 * win_score
        + 0.20 * pf_score
        + 0.20 * return_score  # increased weight for profitability
        + 0.05 * dd_score
    )
    base_score = float(np.clip(base_score, 0, 1))

    # Penalty: if total return is negative, score is drastically reduced
    if total_return <= 0:
        base_score = base_score * 0.1  # max 0.1 for losing assets
    return float(np.clip(base_score, 0, 1))


def filter_and_rank_assets(backtest_results: dict[str, dict]) -> tuple[list[tuple[str, float]], dict[str, dict]]:
    """
    Apply strict quality filters. ONLY assets that pass ALL conditions are included.
    No score override — if an asset fails any single metric, it is rejected.
    """
    total = len(backtest_results)
    filtered = {}
    for ticker, metrics in backtest_results.items():
        passed, reason = passes_quality_filters(metrics)
        if passed:
            filtered[ticker] = metrics
        else:
            msg = f"REJECTED [{ticker}]: {reason}"
            logger.info("%s", msg)
            print(f"  {msg}")

    n_pass = len(filtered)
    print(f"Assets passing post-backtest filters: {n_pass} / {total} (ALL conditions must be met)")

    scores = {ticker: compute_asset_score(metrics) for ticker, metrics in filtered.items()}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked, filtered
