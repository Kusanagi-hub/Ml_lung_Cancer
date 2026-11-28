"""Вторая версия набора данных: когорта 40+ (клинически осмысленный фильтр риска).

Демонстрация версионирования DVC: файл данных меняется, версия фиксируется
через `dvc add`, история хранится в Git (`.dvc`-указатель), сами данные —
в DVC-кэше и remote. Запускается на ветке data-v2.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
MIN_AGE = 40


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("make_data_v2")

    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    data = ROOT / params["data"]["path"]
    df = pd.read_csv(data)
    log.info("Версия 1: %d строк", len(df))
    df2 = df[df["AGE"] >= MIN_AGE].reset_index(drop=True)
    log.info("Версия 2: %d строк (возраст >= %d, отброшено %d)",
             len(df2), MIN_AGE, len(df) - len(df2))
    df2.to_csv(data, index=False)
    log.info("Записано в %s", data)


if __name__ == "__main__":
    sys.exit(main())
