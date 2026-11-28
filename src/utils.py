"""Загрузка и предобработка данных Lung Cancer Dataset.

Логика перенесена из ноутбука ML_main_3.ipynb (ПЗ1) и дополнена для ПЗ2:
границы выбросов теперь обучаются на train и применяются к val/test
без пересчёта — иначе статистика тестовой выборки протекает в обучение.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

TARGET = "PULMONARY_DISEASE"
OUTLIER_COLS = ["ENERGY_LEVEL", "OXYGEN_SATURATION"]


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Файл данных не найден: {path}. Выполните `dvc pull` или укажите --data."
        )
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"В файле {path} нет колонки {TARGET}")
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """YES/NO -> 1/0. Проверка по типу, а не по object: pandas 3 читает строки как str."""
    df = df.copy()
    if not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].map({"NO": 0, "YES": 1})
    return df


def find_outliers_iqr(
    df: pd.DataFrame, cols: list[str], factor: float = 1.5
) -> dict[str, list]:
    """Индексы выбросов по правилу IQR для перечисленных колонок."""
    outliers: dict[str, list] = {}
    for col in cols:
        if col not in df.columns or df[col].isnull().all():
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        outliers[col] = df[(df[col] < lower) | (df[col] > upper)].index.tolist()
    return outliers


def replace_outliers_with_median(
    df: pd.DataFrame, outliers_dict: dict[str, list]
) -> pd.DataFrame:
    df = df.copy()
    for col, idx in outliers_dict.items():
        if idx and col in df.columns:
            median_val = df[col].median()
            df.loc[idx, col] = median_val
    return df


def fit_outlier_bounds(
    df: pd.DataFrame, cols: list[str], factor: float = 1.5
) -> dict[str, tuple[float, float, float]]:
    """Границы IQR и медиана по обучающей выборке: col -> (lower, upper, median)."""
    bounds: dict[str, tuple[float, float, float]] = {}
    for col in cols:
        if col not in df.columns or df[col].isnull().all():
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        bounds[col] = (q1 - factor * iqr, q3 + factor * iqr, df[col].median())
    return bounds


def apply_outlier_bounds(
    df: pd.DataFrame, bounds: dict[str, tuple[float, float, float]]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Заменяет значения вне границ медианой train. Возвращает копию и счётчики."""
    df = df.copy()
    counts: dict[str, int] = {}
    for col, (lower, upper, median) in bounds.items():
        if col not in df.columns:
            continue
        mask = (df[col] < lower) | (df[col] > upper)
        counts[col] = int(mask.sum())
        df.loc[mask, col] = median
    return df, counts


def encode_categoricals(
    X: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Импутация + LabelEncoder для object-колонок. Возвращает X и fitted энкодеры."""
    X = X.copy()
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    encoders: dict[str, LabelEncoder] = {}
    if cat_cols:
        X[cat_cols] = SimpleImputer(strategy="most_frequent").fit_transform(X[cat_cols])
        for col in cat_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
    return X, encoders


def apply_encoders(X: pd.DataFrame, encoders: dict[str, LabelEncoder]) -> pd.DataFrame:
    X = X.copy()
    for col, le in encoders.items():
        if col in X.columns:
            X[col] = X[col].astype(str).map(
                lambda v, _le=le: v if v in _le.classes_ else _le.classes_[0]
            )
            X[col] = le.transform(X[col])
    return X
