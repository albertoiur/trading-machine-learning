"""
Data Layer: download e carregamento de dados financeiros.
Suporta Yahoo Finance, cache local (parquet/csv) e alinhamento multi-ativo.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from config.settings import CACHE_DIR, CACHE_VERSION, DATA_DIR, DEFAULT_END, DEFAULT_START

logger = logging.getLogger(__name__)


def get_last_trading_date() -> datetime:
    """
    Retorna a data do último dia de negociação (exclui fim de semana).
    Se hoje for sábado ou domingo, retorna a sexta-feira anterior.
    """
    today = datetime.now().date()
    while today.weekday() >= 5:  # 5=sábado, 6=domingo
        today -= timedelta(days=1)
    return datetime.combine(today, datetime.min.time())


def tickers_with_stale_cache(
    data_dict: dict[str, pd.DataFrame],
    min_last_date: Optional[datetime] = None,
) -> list[str]:
    """
    Identifica ativos cujo cache está desatualizado (última data no cache
    é anterior ao último dia de negociação).

    Args:
        data_dict: dicionário {ticker: DataFrame} já carregado do cache.
        min_last_date: data mínima aceitável para o último registo. Default: último dia de negociação.

    Returns:
        Lista de tickers que devem ser re-descarregados para atualizar até ao último dia.
    """
    if min_last_date is None:
        min_last_date = get_last_trading_date()
    min_date = min_last_date.date() if hasattr(min_last_date, "date") else min_last_date

    stale = []
    for ticker, df in data_dict.items():
        if df.empty:
            stale.append(ticker)
            continue
        # Cache com versão antiga (ex.: preços ajustados) deve ser re-descarregado
        cache_ver = df.get("_cache_version")
        if cache_ver is None or (hasattr(cache_ver, "iloc") and cache_ver.iloc[0] < CACHE_VERSION):
            logger.info(
                "Cache desatualizado para %s: versão antiga ou ausente. A re-descarregar (preço de fecho real).",
                ticker,
            )
            stale.append(ticker)
            continue
        last_ts = df.index.max()
        if getattr(last_ts, "tzinfo", None) is not None:
            last_ts = last_ts.tz_localize(None)
        last_date = last_ts.date() if hasattr(last_ts, "date") else last_ts
        if last_date < min_date:
            logger.info(
                "Cache desatualizado para %s: última data %s < %s (último dia de negociação). A re-descarregar.",
                ticker,
                last_date,
                min_date,
            )
            stale.append(ticker)
    return stale


def download_assets(
    tickers: list[str],
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
    frequency: str = "1d",
) -> dict[str, pd.DataFrame]:
    """
    Faz download de dados para múltiplos ativos via yfinance.
    Guarda em parquet no cache. Continua mesmo se um ativo falhar.

    Args:
        tickers: Lista de símbolos (ex: ['AMZN', 'MSFT', 'SPY']).
        start_date: Data início. Default: 5 anos atrás.
        end_date: Data fim. Default: hoje.
        frequency: '1d' para diário.

    Returns:
        Dicionário {ticker: DataFrame} com OHLCV. Colunas vazias se falhar.
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("Instale yfinance: pip install yfinance")

    start_date = start_date or pd.Timestamp(DEFAULT_START)
    end_date = end_date or pd.Timestamp(DEFAULT_END)
    tickers = [t.strip().upper() for t in tickers if str(t).strip()]
    if not tickers:
        return {}

    logger.info("A fazer download de %d ativos: %s", len(tickers), tickers)
    data_dict: dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        try:
            obj = yf.Ticker(ticker)
            # auto_adjust=False para obter o preço de fecho real (não ajustado a dividendos/splits)
            df = obj.history(start=start_date, end=end_date, interval=frequency, auto_adjust=False)
            if df.empty or len(df) < 20:
                logger.warning("Ativo %s: dados insuficientes ou vazios (ignorado).", ticker)
                continue
            df = df.rename(columns=str.lower)
            df.index = pd.to_datetime(df.index).tz_localize(None)
            # Marcar versão do cache para invalidar caches antigos (preços ajustados)
            df["_cache_version"] = CACHE_VERSION
            data_dict[ticker] = df
            # Cache em parquet
            cache_path = CACHE_DIR / f"{ticker.replace('.', '_')}.parquet"
            df.to_parquet(cache_path, index=True)
            logger.info("Ativo %s: %d registos guardados em %s", ticker, len(df), cache_path)
        except Exception as e:
            logger.warning("Ativo %s: falha no download - %s. A continuar.", ticker, e)

    return data_dict


def load_local_data(tickers: list[str]) -> dict[str, pd.DataFrame]:
    """
    Carrega dados do cache local (parquet). Se um ficheiro não existir, retorna DataFrame vazio.

    Args:
        tickers: Lista de símbolos.

    Returns:
        Dicionário {ticker: DataFrame}.
    """
    data_dict: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        t = ticker.strip().upper().replace(".", "_")
        path = CACHE_DIR / f"{t}.parquet"
        if path.exists():
            try:
                df = pd.read_parquet(path)
                df.index = pd.to_datetime(df.index)
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                data_dict[ticker.strip().upper()] = df
            except Exception as e:
                logger.warning("Erro a carregar %s: %s", path, e)
        else:
            logger.debug("Cache não encontrado para %s", ticker)
    return data_dict


def align_data(data_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Alinha múltiplos ativos numa única DataFrame multi-index (date, ticker)
    com colunas OHLCV por ativo, ou DataFrame de preços de fecho alinhados.

    Returns:
        DataFrame com índice = datas comuns, colunas = MultiIndex (ticker, OHLCV)
        ou simplesmente preços de fecho: colunas = tickers.
    """
    if not data_dict:
        return pd.DataFrame()

    # Extrair apenas close para alinhamento simples; depois podemos expandir
    closes = {}
    for ticker, df in data_dict.items():
        if "close" in df.columns:
            closes[ticker] = df["close"]
        else:
            closes[ticker] = df.iloc[:, 0]

    aligned = pd.DataFrame(closes)
    aligned = aligned.dropna(how="all").ffill().bfill()
    # Remover linhas com algum NaN restante (datas em que falta algum ativo)
    aligned = aligned.dropna()
    logger.info("Dados alinhados: %d datas, %d ativos", len(aligned), aligned.shape[1])
    return aligned
