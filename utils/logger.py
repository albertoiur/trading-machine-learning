"""Configuração de logging do projeto."""

import logging
import sys
from pathlib import Path

from config.settings import LOG_FORMAT, PROJECT_ROOT


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Cria e configura um logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(handler)
    return logger
