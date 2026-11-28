"""Тесты ПЗ2: данные, разбиение, выбросы без утечки, SMOTE, формат предсказаний."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import predict as predict_module  # noqa: E402
from src.train import (  # noqa: E402
    apply_overrides,
    evaluate,
    load_params,
    prepare,
    split_frames,
)
from src.utils import (  # noqa: E402
    TARGET,
    apply_outlier_bounds,
    encode_target,
    fit_outlier_bounds,
    load_dataset,
)


@pytest.fixture(scope="module")
def params():
    return load_params(ROOT / "params.yaml")


@pytest.fixture(scope="module")
def df(params):
    return load_dataset(ROOT / params["data"]["path"])


@pytest.fixture(scope="module")
def prepared(df, params):
    result = prepare(df, params)
    return result[0], result[1], result[2]


def test_data_schema(df):
    """Датасет ПЗ1: 5000 строк, 18 колонок, пропусков нет, цель YES/NO."""
    assert len(df) == 5000
    assert df.shape[1] == 18
    assert TARGET in df.columns
    assert df.isna().sum().sum() == 0
    assert set(df[TARGET].unique()) == {"YES", "NO"}


def test_encode_target_maps_yes_no(df):
    """Цель превращается в 0/1 и сохраняет число положительных случаев."""
    y = encode_target(df)[TARGET]
    assert set(y.unique()) == {0, 1}
    assert int(y.sum()) == int((df[TARGET] == "YES").sum())


def test_split_sizes_and_stratification(df, params):
    """60/20/20 и сохранение доли положительного класса во всех выборках."""
    (_, y_tr), (_, y_val), (_, y_test) = split_frames(encode_target(df), params)
    assert (len(y_tr), len(y_val), len(y_test)) == (3000, 1000, 1000)
    base = df[TARGET].eq("YES").mean()
    for part in (y_tr, y_val, y_test):
        assert abs(part.mean() - base) < 0.02


def test_outlier_bounds_are_fit_on_train_only():
    """Границы и медиана берутся из train; val только применяется, без пересчёта."""
    train = pd.DataFrame({"ENERGY_LEVEL": [10.0, 11.0, 12.0, 13.0, 14.0]})
    val = pd.DataFrame({"ENERGY_LEVEL": [11.0, 1000.0]})
    bounds = fit_outlier_bounds(train, ["ENERGY_LEVEL"], 1.5)
    _, _, median = bounds["ENERGY_LEVEL"]
    assert median == 12.0

    cleaned, counts = apply_outlier_bounds(val, bounds)
    assert counts == {"ENERGY_LEVEL": 1}
    assert cleaned.loc[0, "ENERGY_LEVEL"] == 11.0   # значение внутри границ не меняется
    assert cleaned.loc[1, "ENERGY_LEVEL"] == median  # выброс заменён медианой train

    # если бы границы считались по train+val, окно было бы шире — проверяем, что утечки нет
    pooled = fit_outlier_bounds(
        pd.concat([train, val], ignore_index=True), ["ENERGY_LEVEL"], 1.5
    )
    assert pooled["ENERGY_LEVEL"][1] > bounds["ENERGY_LEVEL"][1]


def test_prepare_balances_only_train(prepared):
    """SMOTE выравнивает классы в train и не трогает val/test (нет утечки)."""
    (X_tr, y_tr), (X_val, y_val), (X_test, y_test) = prepared
    assert len(X_tr) == len(y_tr)
    assert y_tr.value_counts().nunique() == 1
    assert (len(y_val), len(y_test)) == (1000, 1000)
    assert set(X_tr.columns) == set(X_val.columns) == set(X_test.columns)


def test_predictions_format(prepared):
    """Предсказания: вероятность в [0, 1], длина совпадает с числом объектов."""
    (X_tr, y_tr), (X_val, y_val), _ = prepared
    model = RandomForestClassifier(n_estimators=20, random_state=42).fit(X_tr, y_tr)
    metrics, y_pred = evaluate(y_val, X_val, model)
    assert len(y_pred) == len(y_val)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_predict_script_saves_predictions(prepared, tmp_path):
    """predict.py читает сохранённый bundle и пишет CSV того же размера."""
    (X_tr, y_tr), (X_val, _), _ = prepared
    model = RandomForestClassifier(n_estimators=20, random_state=42).fit(X_tr, y_tr)
    bundle = {
        "model": model,
        "scaler": None,
        "encoders": {},
        "feature_columns": X_val.columns.tolist(),
    }
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(pickle.dumps(bundle))
    input_path = tmp_path / "input.csv"
    X_val.to_csv(input_path, index=False)
    output_path = tmp_path / "preds.csv"

    predict_module.main(
        ["--model-path", str(model_path), "--input", str(input_path), "--output", str(output_path)]
    )
    preds = pd.read_csv(output_path)
    assert len(preds) == len(X_val)
    assert set(preds["prediction"].unique()) <= {0, 1}


def test_apply_overrides_updates_nested_param():
    """--set меняет вложенный параметр, None читается как None, а не строкой."""
    params = {"model": {"n_estimators": 100, "max_depth": 10}}
    updated = apply_overrides(params, ["model.n_estimators=200", "model.max_depth=None"])
    assert updated["model"]["n_estimators"] == 200
    assert updated["model"]["max_depth"] is None
