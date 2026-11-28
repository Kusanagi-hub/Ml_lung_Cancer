"""Настройка логирования проекта: stdout + файл, уровни INFO/WARNING/ERROR."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
DATE_FORMAT = "%H:%M:%S"


def setup_logging(log_path: str | Path, level: int = logging.INFO) -> Path:
    """Настраивает корневой логгер и возвращает путь к файлу журнала."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        datefmt=DATE_FORMAT,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, "a", encoding="utf-8"),
        ],
        force=True,
    )
    return log_path
