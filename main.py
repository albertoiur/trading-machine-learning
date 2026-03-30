#!/usr/bin/env python3
"""
Pipeline principal: pesquisa → treino → validação → simulação → avaliação.
Pede ao utilizador os ativos (separados por vírgula), executa o pipeline e gera relatório.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Garantir que o projeto está no path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from config.settings import (
    DEFAULT_END,
    DEFAULT_START,
    THRESHOLD_BUY,
    THRESHOLD_SELL,
)
from data.data_loader import (
    download_assets,
    load_local_data,
    align_data,
    tickers_with_stale_cache,
)
from features.feature_engineering import (
    add_cross_sectional_features,
    build_features_single_asset,
    prepare_ml_dataset,
)
from regime.regime_detector import add_regime_feature
from models.lightgbm_model import LightGBMReturnModel
from models.logistic_meta_model import LogisticMetaModel
from models.ensemble import (
    compute_final_signal_score,
    score_to_signal,
    regime_to_bull_weight,
)
from backtesting.backtester import run_walk_forward_backtest
from evaluation.metrics import (
    evaluate_performance,
    plot_equity_drawdown,
    plot_returns_distribution,
    compute_returns_from_equity,
)
from utils.logger import setup_logger
from asset_selection.asset_profiler import profile_asset, _empty_profile
from asset_selection.asset_ranker import quick_backtest_score, AssetRankingModel
from asset_selection.universe_filter import (
    select_best_assets,
    generate_asset_selection_summary,
    generate_universe_filter_report,
)
from asset_selection.universe_builder import get_default_universe
from asset_selection.heuristic_filters import (
    apply_heuristic_filters,
    compute_hybrid_scores_batch,
)
from asset_selection.post_backtest_filter import filter_and_rank_assets, compute_asset_score

logger = setup_logger(__name__, logging.INFO)


def get_user_assets() -> list[str]:
    """Pede ao utilizador os ativos (separados por vírgula)."""
    print("Introduza os ativos a analisar (separados por vírgula):")
    print("Exemplos: AMZN | AMZN,MSFT,SPY | BCP.LS,EDP.LS,GALP.LS")
    line = input().strip()
    if not line:
        logger.warning("Nenhum ativo introduzido. A usar SPY por defeito.")
        return ["SPY"]
    return [t.strip().upper() for t in line.split(",") if t.strip()]


def run_pipeline(tickers: list[str], data_dict: dict | None = None) -> dict:
    """
    Executa: download (se necessário) → features → regimes → treino → sinais → backtest → métricas.
    Se data_dict for fornecido, usa esses dados e não faz download.
    Devolve dicionário com resultados por ativo e relatório.
    """
    # 1) Download dados (ou usar data_dict fornecido)
    if data_dict is not None:
        data_dict = {k: v for k, v in data_dict.items() if k in tickers}
        logger.info("Passo 1: Dados fornecidos (%d ativos)", len(data_dict))
    else:
        logger.info("Passo 1: Download de dados")
        data_dict = load_local_data(tickers)
        if not data_dict:
            data_dict = download_assets(tickers, start_date=pd.Timestamp(DEFAULT_START), end_date=pd.Timestamp(DEFAULT_END))
    if not data_dict:
        raise RuntimeError("Não foi possível obter dados para nenhum ativo.")

    tickers = list(data_dict.keys())
    logger.info("Ativos disponíveis: %s", tickers)

    # 2) Features por ativo
    logger.info("Passo 2: Feature engineering")
    features_dict = {}
    for t in tickers:
        features_dict[t] = build_features_single_asset(data_dict[t].copy())
    # Cross-sectional se houver múltiplos ativos
    benchmark = "SPY" if "SPY" in tickers else tickers[0]
    features_dict = add_cross_sectional_features(features_dict, benchmark_ticker=benchmark)

    # 3) Regime (usar benchmark)
    logger.info("Passo 3: Deteção de regimes (índice: %s)", benchmark)
    prices_bench = data_dict[benchmark]["close"] if "close" in data_dict[benchmark].columns else data_dict[benchmark].iloc[:, 0]
    regime_series, regime_model = add_regime_feature(prices_bench, n_regimes=4)

    # 4) Definir colunas de features (excluir targets e preços)
    exclude = [
        "future_return_5d", "future_return_10d", "binary_up_5d", "binary_up_10d",
        "open", "high", "low", "close", "volume",
    ]
    first_df = features_dict[tickers[0]]
    feature_cols = [c for c in first_df.columns if c not in exclude and first_df[c].dtype in ["float64", "int64"]]
    target_col = "binary_up_5d"
    horizon = 5

    results = {}
    report_lines = ["# Relatório do Sistema de Trading Quantitativo\n", f"Ativos: {tickers}\n"]
    out_dir = PROJECT_ROOT / "output"
    out_dir.mkdir(exist_ok=True)

    for ticker in tickers:
        logger.info("Processar ativo: %s", ticker)
        df = features_dict[ticker].copy()
        # Alinhar regime com as datas do ativo
        regime_aligned = regime_series.reindex(df.index).ffill().bfill()
        df["regime"] = regime_aligned
        df["regime_bull_weight"] = regime_to_bull_weight(regime_aligned.values)
        # Volatilidade como score (inverso: menor vol = maior score)
        if "vol_20" in df.columns:
            vol = df["vol_20"].replace(0, np.nan)
            df["vol_score"] = 1 - (vol / vol.quantile(0.9)).clip(0, 1)
        else:
            df["vol_score"] = 0.5
        df["vol_score"] = df["vol_score"].fillna(0.5)

        # Split treino / teste (últimos 20% teste)
        df = df.dropna(subset=[target_col]).dropna(how="all", subset=feature_cols)
        n = len(df)
        if n < 252:
            logger.warning("Ativo %s: dados insuficientes (%d dias). Ignorado.", ticker, n)
            continue
        split_idx = int(n * 0.8)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        X_train, y_train = prepare_ml_dataset(train_df, target_col=target_col, feature_columns=feature_cols)
        X_test, y_test = prepare_ml_dataset(test_df, target_col=target_col, feature_columns=feature_cols)
        if X_train.empty or X_test.empty:
            continue

        # Treinar LightGBM
        lgb = LightGBMReturnModel(n_estimators=150, max_depth=5)
        lgb.train(X_train, y_train, X_val=X_test, y_val=y_test)

        # Meta-modelo (opcional): combina prob LGB + regime + vol
        meta_X_train = pd.DataFrame({
            "prob_lgb": lgb.probability_positive(X_train),
            "regime_bull": train_df.loc[X_train.index, "regime_bull_weight"].reindex(X_train.index).ffill().values,
            "vol_score": train_df.loc[X_train.index, "vol_score"].reindex(X_train.index).ffill().values,
        }).fillna(0.5)
        meta_y = (y_train > 0).astype(int)
        meta = LogisticMetaModel(C=0.5)
        meta.train(meta_X_train, meta_y)

        # Previsões no teste
        prob_lgb = lgb.probability_positive(X_test)
        exp_ret = lgb.expected_return(X_test)
        meta_X_test = pd.DataFrame({
            "prob_lgb": prob_lgb,
            "regime_bull": test_df.loc[X_test.index, "regime_bull_weight"].reindex(X_test.index).ffill().values,
            "vol_score": test_df.loc[X_test.index, "vol_score"].reindex(X_test.index).ffill().values,
        }).fillna(0.5)
        prob_meta = meta.predict_proba(meta_X_test)[:, 1]

        score = compute_final_signal_score(
            prob_positive=prob_meta,
            expected_return=exp_ret,
            regime_bull_weight=meta_X_test["regime_bull"].values,
            volatility_score=meta_X_test["vol_score"].values,
            weights={"prob": 0.5, "return": 0.2, "regime": 0.2, "vol": 0.1},
        )
        signal = score_to_signal(score, threshold_buy=THRESHOLD_BUY, threshold_sell=THRESHOLD_SELL)

        # Alinhar com preços de teste
        prices_test = data_dict[ticker]["close"].reindex(test_df.index).ffill().dropna()
        signal_series = pd.Series(signal, index=X_test.index).reindex(prices_test.index).ffill().fillna(0)
        common = prices_test.index.intersection(signal_series.index)
        prices_test = prices_test.loc[common]
        signal_series = signal_series.loc[common]

        equity_curve, trades_log, drawdowns = run_walk_forward_backtest(prices_test, signal_series)
        metrics = evaluate_performance(equity_curve, trades_log)
        metrics["N_Trades"] = len(trades_log)
        results[ticker] = {
            "equity_curve": equity_curve,
            "trades_log": trades_log,
            "drawdowns": drawdowns,
            "metrics": metrics,
            "signal_series": signal_series,
        }
        report_lines.append(f"\n## {ticker}\n")
        for k, v in metrics.items():
            if isinstance(v, float):
                report_lines.append(f"- **{k}**: {v:.4f}\n")
            else:
                report_lines.append(f"- **{k}**: {v}\n")

        # Gráficos por ativo
        plot_equity_drawdown(equity_curve, drawdowns, save_path=out_dir / f"{ticker}_equity_drawdown.png")
        rets = compute_returns_from_equity(equity_curve)
        plot_returns_distribution(rets, save_path=out_dir / f"{ticker}_returns_dist.png")

    # Relatório agregado
    if results:
        report_lines.append("\n## Resumo\n")
        for t, r in results.items():
            report_lines.append(f"- **{t}**: CAGR={r['metrics'].get('CAGR (%)', 0):.2f}%, Sharpe={r['metrics'].get('Sharpe Ratio', 0):.2f}, MaxDD={r['metrics'].get('Max Drawdown (%)', 0):.2f}%\n")
        report_path = out_dir / "relatorio.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.writelines(report_lines)
        logger.info("Relatório guardado: %s", report_path)

    return {"results": results, "report_path": out_dir / "relatorio.md", "report_lines": report_lines}


def _actionable_advice(position: int, signal_last: int) -> str:
    """Converte posição e sinal do último dia em conselho acionável."""
    if signal_last == 1:
        return "ACTION: BUY NOW"
    if signal_last == -1:
        return "ACTION: CLOSE POSITION / SELL"
    if position > 0:
        return "ACTION: HOLD (Ride the trend)"
    return "ACTION: WAIT (Stay in Cash)"


def generate_current_trading_signals(
    selected: list[str],
    results: dict,
    data_dict: dict,
    ranking_scores: dict | None = None,
) -> str:
    """
    Gera a secção 'Sinais de Trading Atuais (Último Dia)' para o relatório e para o terminal.
    Para cada ativo selecionado com dados no backtest: data, preço, posição, sinal, conselho.
    """
    lines = [
        "## Sinais de Trading Atuais (Último Dia)\n",
        "\n*Sinais gerados pelo modelo no último dia de dados disponível. "
        "Verifica se os dados estão atualizados até hoje.*\n\n",
    ]
    for ticker in selected:
        if ticker not in results or "signal_series" not in results[ticker]:
            lines.append(f"### {ticker}\n- Sem dados de sinal (ativo não processado no backtest).\n\n")
            continue
        signal_series = results[ticker]["signal_series"]
        if signal_series.empty:
            lines.append(f"### {ticker}\n- Sem dados de sinal.\n\n")
            continue
        last_date = signal_series.index[-1]
        signal_last = int(signal_series.iloc[-1])
        position = signal_last
        close_val = None
        if ticker in data_dict:
            df = data_dict[ticker]
            close_col = df["close"] if "close" in df.columns else df.iloc[:, 0]
            close_col = close_col.dropna()
            if last_date in close_col.index:
                close_val = float(close_col.loc[last_date])
            elif len(close_col) > 0:
                # Usar último preço disponível até à data
                up_to = close_col.loc[close_col.index <= last_date] if hasattr(close_col.index, "__le__") else close_col
                close_val = float(up_to.iloc[-1]) if len(up_to) > 0 else float(close_col.iloc[-1])
        signal_txt = "Buy" if signal_last == 1 else ("Sell" if signal_last == -1 else "Nenhum")
        position_txt = "1 (Comprado)" if position == 1 else ("-1 (Vendido)" if position == -1 else "0 (Neutro)")
        advice = _actionable_advice(position, signal_last)
        score_str = ""
        if ranking_scores and ticker in ranking_scores:
            score_str = f"- **Tendência (Score):** {ranking_scores[ticker]:.2f}\n"
        lines.append(f"### {ticker}\n")
        lines.append(f"- **Data:** {last_date.strftime('%Y-%m-%d') if hasattr(last_date, 'strftime') else last_date}\n")
        if close_val is not None:
            lines.append(f"- **Preço Fecho:** {close_val:.4f}\n")
        lines.append(f"- **Posição Atual:** {position_txt}\n")
        lines.append(f"- **Sinal Último Dia:** {signal_txt}\n")
        if score_str:
            lines.append(score_str)
        lines.append(f"- **Conselho:** {advice}\n\n")
    return "".join(lines)


def print_current_trading_signals(
    selected: list[str],
    results: dict,
    data_dict: dict,
    ranking_scores: dict | None = None,
) -> None:
    """Imprime no terminal os sinais atuais (último dia) para cada ativo selecionado."""
    print("\n" + "=" * 60)
    print("## Sinais de Trading Atuais (Último Dia)")
    print("=" * 60)
    for ticker in selected:
        if ticker not in results or "signal_series" not in results[ticker]:
            print(f"\nAtivo: {ticker}  |  Sem dados de sinal.")
            continue
        signal_series = results[ticker]["signal_series"]
        if signal_series.empty:
            print(f"\nAtivo: {ticker}  |  Sem dados de sinal.")
            continue
        last_date = signal_series.index[-1]
        signal_last = int(signal_series.iloc[-1])
        position = signal_last
        close_val = None
        if ticker in data_dict:
            df = data_dict[ticker]
            close_col = df["close"] if "close" in df.columns else df.iloc[:, 0]
            close_col = close_col.dropna()
            if len(close_col) > 0:
                if last_date in close_col.index:
                    close_val = float(close_col.loc[last_date])
                else:
                    up_to = close_col[close_col.index <= last_date] if len(close_col) > 0 else close_col
                    close_val = float(up_to.iloc[-1]) if len(up_to) > 0 else float(close_col.iloc[-1])
        signal_txt = "Buy" if signal_last == 1 else ("Sell" if signal_last == -1 else "Nenhum")
        position_txt = "1 (Comprado)" if position == 1 else ("-1 (Vendido)" if position == -1 else "0 (Neutro)")
        advice = _actionable_advice(position, signal_last)
        score_str = f"  Tendência (Score): {ranking_scores.get(ticker, 0):.2f}" if ranking_scores else ""
        print(f"\nAtivo: {ticker}")
        print(f"  Data: {last_date.strftime('%Y-%m-%d') if hasattr(last_date, 'strftime') else last_date}")
        if close_val is not None:
            print(f"  Preço Fecho: {close_val:.4f}")
        print(f"  Posição Atual: {position_txt}")
        print(f"  Sinal Último Dia: {signal_txt}{score_str}")
        print(f"  Conselho: {advice}")
    print("\n" + "=" * 60)


# Limiares do Final Safety Check (backtest completo)
FINAL_MIN_CAGR_PCT = 0.0
FINAL_MIN_SHARPE = 0.2


def apply_final_safety_check(
    selected: list[str],
    results: dict,
) -> tuple[list[str], list[tuple[str, str]]]:
    """
    Remove ativos que passaram no Quick Backtest mas falharam no Full Backtest.
    Condições: CAGR > 0% e Sharpe >= 0.2 (métricas do backtest completo).
    Retorna (lista final de selecionados, lista de (ticker, motivo) removidos).
    """
    final_selected = []
    removed = []
    for ticker in selected:
        if ticker not in results or "metrics" not in results[ticker]:
            removed.append((ticker, "sem métricas do full backtest"))
            continue
        m = results[ticker]["metrics"]
        cagr = m.get("CAGR (%)")
        sharpe = m.get("Sharpe Ratio")
        if cagr is None:
            cagr = -100.0
        if sharpe is None:
            sharpe = -1.0
        if cagr <= FINAL_MIN_CAGR_PCT:
            removed.append((ticker, f"CAGR full backtest {cagr:.1f}% <= {FINAL_MIN_CAGR_PCT}%"))
            continue
        if sharpe < FINAL_MIN_SHARPE:
            removed.append((ticker, f"Sharpe full backtest {sharpe:.3f} < {FINAL_MIN_SHARPE}"))
            continue
        final_selected.append(ticker)
    return final_selected, removed


def run_asset_selection(
    data_dict: dict,
    min_sharpe: float = 0.5,
    top_n: int = 5,
) -> tuple[list[str], dict, dict]:
    """
    Fluxo híbrido: perfil → filtros heurísticos → quick backtest (só sobreviventes) → score híbrido → ML ranking → seleção.
    Retorna (tickers selecionados, ranking_results para relatório, filter_results para secção Universo e Filtros).
    """
    tickers = list(data_dict.keys())
    if len(tickers) == 0:
        return [], {}, {}

    n_initial = len(tickers)
    print("A avaliar universo de ativos...")

    # 1) Asset profiling (todos)
    profiles = {}
    for t in tickers:
        try:
            df = data_dict[t]
            profiles[t] = profile_asset(df)
        except Exception as e:
            logger.warning("Ativo %s: falha no profiling - %s", t, e)
            profiles[t] = _empty_profile()

    # 2) Filtros heurísticos
    filter_result = apply_heuristic_filters(profiles)
    selected_profiles = filter_result["selected"]
    heuristic_rejected = filter_result["rejected"]
    survivors = list(selected_profiles.keys())
    n_after_heuristic = len(survivors)

    if not survivors:
        # Se todos rejeitados, usar todos (fallback)
        survivors = tickers
        selected_profiles = {t: profiles[t] for t in tickers}
        heuristic_rejected = {}

    # 3) Quick backtest apenas nos sobreviventes
    quick_scores = {}
    for t in survivors:
        try:
            df = data_dict[t]
            close = df["close"] if "close" in df.columns else df.iloc[:, 0]
            quick_scores[t] = quick_backtest_score({"prices": close})
        except Exception as e:
            logger.warning("Ativo %s: falha no quick backtest - %s", t, e)
            quick_scores[t] = {
                "sharpe": 0.0, "win_rate": 0.0, "avg_trade_return": 0.0, "profit_factor": 0.0,
                "total_return": 0.0, "max_drawdown": 1.0, "cagr_pct": -100.0,
            }

    n_after_quick_backtest = len(quick_scores)

    # 4) Post-backtest filtering + true ranking (strict: ONLY assets that pass ALL filters)
    TOP_N = min(10, max(1, top_n))
    ranked_assets, filtered_metrics = filter_and_rank_assets(quick_scores)
    selected = [ticker for ticker, _ in ranked_assets[:TOP_N]]
    # No fallback: do not add assets that failed the robustness filters

    n_final = len(selected)
    # Scores completos para todos os sobreviventes (para relatório e display)
    asset_scores = {t: compute_asset_score(quick_scores[t]) for t in survivors}
    ranking = sorted(asset_scores.items(), key=lambda x: x[1], reverse=True)
    rejected_after_ranking = [t for t in survivors if t not in selected]

    ranking_results = {
        "ranking": ranking,
        "selected": selected,
        "rejected": rejected_after_ranking,
        "scores": asset_scores,
        "filtered_metrics": filtered_metrics,
        "ranked_assets": ranked_assets,
        "backtest_metrics": quick_scores,
    }

    n_after_post_backtest = len(filtered_metrics)
    filter_results = {
        "n_initial": n_initial,
        "n_after_heuristic": n_after_heuristic,
        "n_after_quick_backtest": n_after_quick_backtest,
        "n_after_post_backtest": n_after_post_backtest,
        "n_final_selected": n_final,
        "heuristic_rejected": heuristic_rejected,
        "selected_tickers": selected,
    }

    # Output no terminal
    print(f"Universo inicial: {n_initial} ativos")
    print(f"Após filtros heurísticos: {n_after_heuristic} ativos")
    print(f"Após quick backtest: {n_after_quick_backtest} ativos")
    print(f"Ativos finais selecionados: {n_final}\n")
    print("--- FINAL SELECTED ASSETS ---")
    for i, t in enumerate(selected, 1):
        print(f"  {i}) {t:12s}  score={asset_scores.get(t, 0):.2f}")
    if rejected_after_ranking:
        print("\nRejeitados no ranking final:")
        for t in rejected_after_ranking:
            print(f"  - {t:12s} (score {asset_scores.get(t, 0):.2f})")
    print("\nA executar estratégia apenas nos ativos selecionados...")

    return selected, ranking_results, filter_results


def main() -> int:
    """Entrada principal."""
    print("Sistema Quantitativo de Trading com Machine Learning")
    print("=" * 50)
    user_assets = get_user_assets()
    try:
        # 1) Universo completo: input do utilizador + universo base (sem duplicados)
        default_universe = get_default_universe()
        full_universe = list(dict.fromkeys([t.upper() for t in user_assets] + default_universe))
        print(f"Ativos introduzidos: {', '.join(user_assets)}")
        print(f"Universo total (utilizador + base): {len(full_universe)} ativos\n")

        # 2) Download dados: cache primeiro; re-descarregar ativos em falta ou com cache desatualizado
        data_dict = load_local_data(full_universe)
        missing = [t for t in full_universe if t not in data_dict]
        stale = tickers_with_stale_cache(data_dict)
        to_download = list(dict.fromkeys(missing + stale))
        if to_download:
            extra = download_assets(
                to_download,
                start_date=pd.Timestamp(DEFAULT_START),
                end_date=pd.Timestamp(DEFAULT_END),
            )
            data_dict.update(extra)
        # Remover coluna de metadados do cache para não entrar em features/backtest
        for t in data_dict:
            data_dict[t].drop(columns=["_cache_version"], errors="ignore", inplace=True)
        if not data_dict:
            raise RuntimeError("Não foi possível obter dados para nenhum ativo.")
        tickers_available = list(data_dict.keys())

        # 3) Seleção híbrida: filtros heurísticos → quick backtest (sobreviventes) → score híbrido → ML ranking
        selected, ranking_results, filter_results = run_asset_selection(
            data_dict,
            min_sharpe=0.5,
            top_n=max(2, min(10, len(tickers_available))),
        )

        # 4) Pipeline ML completo apenas nos selecionados (skip se nenhum passou nos filtros)
        if not selected:
            print("\nNenhum ativo passou nos filtros de robustez (CAGR>0%, Sharpe>0.4, etc.). Pipeline completo omitido.")
            out = {"results": {}, "report_path": PROJECT_ROOT / "output" / "relatorio.md", "report_lines": []}
        else:
            out = run_pipeline(selected, data_dict=data_dict)

        # 5) Final Safety Check: remover falsos positivos (full backtest CAGR <= 0 ou Sharpe < 0.2)
        results = out.get("results", {})
        final_selected, safety_removed = apply_final_safety_check(selected, results)
        if safety_removed:
            print("\n--- Final Safety Check (Full Backtest) ---")
            for ticker, reason in safety_removed:
                print(f"  REMOVED [{ticker}]: {reason}")
            print(f"Selected assets after safety check: {final_selected}\n")

        # 6) Sinais de trading atuais (último dia) — apenas ativos que passaram no safety check
        ranking_scores = ranking_results.get("scores", {}) if ranking_results else {}
        print_current_trading_signals(final_selected, results, data_dict, ranking_scores)

        # 7) Relatório: usar final_selected na lista de selecionados; incluir secção "Removed in Safety Check"
        report_path = out.get("report_path", PROJECT_ROOT / "output" / "relatorio.md")
        report_lines = out.get("report_lines", [])
        filter_results_final = dict(filter_results)
        filter_results_final["selected_tickers"] = final_selected
        filter_results_final["n_final_selected"] = len(final_selected)
        universe_section = generate_universe_filter_report(filter_results_final)
        # Atualizar ranking_results para o relatório refletir final_selected
        if ranking_results:
            ranking_results = dict(ranking_results)
            ranking_results["selected"] = final_selected
            ranking_results["rejected"] = list(set(ranking_results.get("rejected", [])) | {t for t, _ in safety_removed})
        selection_section = generate_asset_selection_summary(ranking_results) if ranking_results else ""
        if safety_removed:
            selection_section += "\n### Removidos no Final Safety Check (Full Backtest)\n"
            selection_section += "*Ativos que passaram no Quick Backtest mas falharam no backtest completo (CAGR ≤ 0% ou Sharpe < 0.2).*\n\n"
            for ticker, reason in safety_removed:
                selection_section += f"- **{ticker}**: {reason}\n"
            selection_section += "\n"
        signals_section = generate_current_trading_signals(final_selected, results, data_dict, ranking_scores)
        new_lines = [
            "# Relatório do Sistema de Trading Quantitativo\n",
            f"Universo analisado: {len(tickers_available)} ativos (de {len(full_universe)} solicitados)\n",
            f"Ativos selecionados para estratégia (após Final Safety Check): {final_selected}\n\n",
            universe_section,
            "\n---\n\n",
            selection_section,
            "\n---\n\n",
            signals_section,
            "\n---\n\n",
        ]
        rest = [
            l for l in report_lines
            if l.strip() and not l.startswith("# Relatório") and "Ativos:" not in l and "Universo" not in l
        ]
        with open(report_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
            f.writelines(rest)
        logger.info("Relatório atualizado com secção Universo, Filtros e Sinais Atuais.")

        print("\nConclusão: Pipeline concluído com sucesso.")
        print("Consulte a pasta output/ para gráficos e relatório (relatorio.md).")
        return 0
    except Exception as e:
        logger.exception("Erro no pipeline: %s", e)
        print(f"Erro: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
