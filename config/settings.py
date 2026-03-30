"""Configurações globais do sistema de trading."""

from pathlib import Path
from datetime import datetime, timedelta

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR = DATA_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)
MODELS_DIR = PROJECT_ROOT / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
# Versão do cache: incrementar para forçar re-download (ex.: ao mudar preço ajustado → real)
CACHE_VERSION = 2

# Datas padrão (últimos ~5 anos para treino/validação) (últimos ~5 anos para treino/validação)
DEFAULT_END = datetime.now()
DEFAULT_START = DEFAULT_END - timedelta(days=365 * 5)

# Feature / target
RETURN_HORIZONS = [5, 10, 20]
MA_WINDOWS = [10, 20, 50, 200]
VOL_WINDOWS = [10, 20, 60]

# Backtest
DEFAULT_TRANSACTION_COST_BPS = 10  # 0.1%
DEFAULT_SLIPPAGE_BPS = 5
INITIAL_CAPITAL = 1_000_000
WALK_FORWARD_TRAIN_DAYS = 252 * 2  # ~2 anos
WALK_FORWARD_TEST_DAYS = 63  # ~3 meses

# Ensemble
THRESHOLD_BUY = 0.6
THRESHOLD_SELL = 0.4

# Logging
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
