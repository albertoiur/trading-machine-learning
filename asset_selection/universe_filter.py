"""
Universe Filter: seleção dos melhores ativos por score e geração do resumo de seleção.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def select_best_assets(
    asset_scores: dict[str, float],
    min_sharpe: float = 0.5,
    top_n: int = 5,
) -> list[str]:
    """
    Seleciona ativos que passam no filtro e devolve os top N por score.

    Lógica:
    - Incluir apenas ativos com score >= min_sharpe (score é proxy de Sharpe esperado).
    - Ordenar por score descendente.
    - Retornar até top_n ativos.

    Args:
        asset_scores: {ticker: score} (ex.: score do AssetRankingModel ou quick backtest sharpe).
        min_sharpe: score mínimo para ser elegível.
        top_n: número máximo de ativos a selecionar.

    Returns:
        Lista de tickers selecionados.
    """
    eligible = [(t, s) for t, s in asset_scores.items() if s >= min_sharpe]
    eligible.sort(key=lambda x: x[1], reverse=True)
    selected = [t for t, _ in eligible[:top_n]]
    return selected


def generate_asset_selection_summary(ranking_results: dict[str, Any]) -> str:
    """
    Gera texto explicativo da seleção de ativos para o relatório.

    Args:
        ranking_results: dict com pelo menos:
            - "ranking": list of (ticker, score) ordenado
            - "selected": list of tickers selecionados
            - "rejected": list of tickers rejeitados
            - opcional: "profiles" ou "scores" para explicar

    Returns:
        Parágrafo em markdown para incluir no relatório.
    """
    selected = ranking_results.get("selected", [])
    rejected = ranking_results.get("rejected", [])
    ranking = ranking_results.get("ranking", [])
    if not ranking:
        ranking = [(t, ranking_results.get("scores", {}).get(t, 0)) for t in selected + rejected]

    lines = [
        "## Seleção de Ativos\n",
        "### Ranking completo\n",
    ]
    for i, (ticker, score) in enumerate(ranking, 1):
        status = "✓ selecionado" if ticker in selected else "rejeitado"
        lines.append(f"- {i}) **{ticker}** (score {score:.2f}) — {status}\n")

    lines.append("\n### Ativos selecionados\n")
    for t in selected:
        lines.append(f"- {t}\n")

    # Métricas do post-backtest por ativo selecionado (score, sharpe, win rate, etc.)
    filtered_metrics = ranking_results.get("filtered_metrics", {})
    backtest_metrics = ranking_results.get("backtest_metrics", {})
    scores_dict = ranking_results.get("scores", {})
    if selected and (filtered_metrics or backtest_metrics or scores_dict):
        lines.append("\n### Métricas do quick backtest (ativos selecionados)\n")
        for t in selected:
            m = filtered_metrics.get(t) or backtest_metrics.get(t, {})
            score = scores_dict.get(t, 0)
            sharpe = m.get("sharpe")
            wr = m.get("win_rate")
            pf = m.get("profit_factor")
            max_dd = m.get("max_drawdown")
            tot_ret = m.get("total_return")
            lines.append(f"- **{t}**: ")
            parts = [f"score={score:.2f}"]
            if sharpe is not None:
                parts.append(f"sharpe={sharpe:.3f}")
            if wr is not None:
                parts.append(f"win_rate={wr:.1f}%")
            if pf is not None:
                parts.append(f"profit_factor={pf:.2f}")
            if max_dd is not None:
                parts.append(f"max_drawdown={max_dd*100:.1f}%")
            if tot_ret is not None:
                parts.append(f"total_return={tot_ret*100:.1f}%")
            lines.append(", ".join(parts) + "\n")

    lines.append("\n### Ativos rejeitados\n")
    if rejected:
        for t in rejected:
            lines.append(f"- {t}\n")
    else:
        lines.append("- Nenhum (todos elegíveis ou universo pequeno).\n")

    # Explicação automática com base em scores
    if ranking:
        avg_selected = sum(s for t, s in ranking if t in selected) / len(selected) if selected else 0
        avg_rejected = sum(s for t, s in ranking if t in rejected) / len(rejected) if rejected else 0
        lines.append("\n### Explicação automática\n")
        lines.append(
            "O sistema avaliou todos os ativos com um backtest rápido (momentum) e um modelo de ranking. "
            "Foram selecionados os ativos onde a estratégia apresenta maior expectativa de desempenho (score mais alto). "
        )
        if rejected and selected:
            lines.append(
                f"Em média, os ativos selecionados têm score {avg_selected:.2f} e os rejeitados {avg_rejected:.2f}. "
            )
        lines.append(
            "A estratégia tende a funcionar melhor em ativos com maior persistência de momentum e volatilidade "
            "adequada; ativos rejeitados podem ter menor edge ou perfil menos compatível com o modelo.\n"
        )

    return "".join(lines)


def generate_universe_filter_report(filter_results: dict[str, Any]) -> str:
    """
    Gera a secção "Universo e Filtros" do relatório final.

    Args:
        filter_results: dict com:
            - "n_initial": int
            - "n_after_heuristic": int
            - "n_after_quick_backtest": int (opcional)
            - "n_final_selected": int
            - "heuristic_rejected": {ticker: reason}
            - "selected_tickers": list (opcional)
    """
    n_i = filter_results.get("n_initial", 0)
    n_heur = filter_results.get("n_after_heuristic", 0)
    n_after_bt = filter_results.get("n_after_quick_backtest", n_heur)
    n_after_post_bt = filter_results.get("n_after_post_backtest", n_after_bt)
    n_final = filter_results.get("n_final_selected", 0)
    rejected = filter_results.get("heuristic_rejected", {})
    selected = filter_results.get("selected_tickers", [])

    lines = [
        "## Universo e Filtros\n",
        f"- **Universo inicial:** {n_i} ativos\n",
        f"- **Após filtros heurísticos:** {n_heur} ativos\n",
        f"- **Após quick backtest:** {n_after_bt} ativos\n",
        f"- **Após filtros pós-backtest:** {n_after_post_bt} ativos\n",
        f"- **Ativos finais selecionados:** {n_final}\n",
        "\n### Rejeitados pelos filtros heurísticos (com razão)\n",
    ]
    if rejected:
        for ticker, reason in sorted(rejected.items()):
            lines.append(f"- **{ticker}**: {reason}\n")
    else:
        lines.append("- Nenhum.\n")

    if selected:
        lines.append("\n### Ativos finais para trading\n")
        for t in selected:
            lines.append(f"- {t}\n")

    return "".join(lines)
