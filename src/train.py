"""Обучение модели детекции лёгочных заболеваний (ПЗ2: воспроизводимый эксперимент).

Продолжение ПЗ1 (Ml_lung_Cancer): тот же пайплайн
данные -> split -> выбросы -> SMOTE -> модель -> метрики,
но параметры берутся из params.yaml, каждый прогон пишется в MLflow,
а ход обучения — в logs/train.log (INFO/WARNING/ERROR).

Артефакты в --output-dir (results/): metrics.json, classification_report.txt,
confusion_matrix.png, feature_importance.csv (для rf/dt).
Модель: --models-dir/<model>_seed<seed>.pkl (dict: model, scaler, encoders,
feature_columns, params).
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import yaml  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from src.logging_setup import setup_logging  # noqa: E402
from src.utils import (  # noqa: E402
    TARGET,
    apply_encoders,
    apply_outlier_bounds,
    encode_categoricals,
    encode_target,
    fit_outlier_bounds,
    load_dataset,
)

log = logging.getLogger("train")
MODELS = ["rf", "logreg", "knn", "svm", "dt"]


# ------------------------------------------------------------------ конфигурация
def load_params(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as exc:
        log.error("Не удалось прочитать конфиг %s: %s", path, exc)
        raise


def apply_overrides(params: dict, overrides: list[str]) -> dict:
    """--set model.n_estimators=200 -> params['model']['n_estimators'] = 200."""
    for item in overrides:
        key, _, raw = item.partition("=")
        section, _, name = key.partition(".")
        if not name:
            raise ValueError(f"Ожидается section.key=value, получено: {item}")
        value = yaml.safe_load(raw)
        if isinstance(value, str) and value.lower() in ("none", "null", "~"):
            value = None
        params.setdefault(section, {})[name] = value
        log.info("Переопределение: %s = %r", key, value)
    return params


def flatten(prefix: str, d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(f"{prefix}{k}.", v))
        else:
            out[f"{prefix}{k}"] = v
    return out


def resolve_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def data_version(data_path: Path) -> str:
    """md5 версии данных из файла-указателя DVC (тег MLflow data_md5)."""
    dvc_file = data_path.with_name(data_path.name + ".dvc")
    if not dvc_file.exists():
        return "no-dvc"
    text = dvc_file.read_text(encoding="utf-8")
    return text.split("md5: ")[1].split()[0] if "md5: " in text else "unknown"


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ------------------------------------------------------------------ модель и обучение
def build_model(m: dict, seed: int):
    name = m["type"]
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=m.get("n_estimators", 100),
            max_depth=m.get("max_depth"),
            min_samples_split=m.get("min_samples_split", 2),
            min_samples_leaf=m.get("min_samples_leaf", 1),
            n_jobs=m.get("n_jobs", -1),
            random_state=seed,
        )
    if name == "logreg":
        return LogisticRegression(random_state=seed, max_iter=m.get("max_iter", 1000))
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=m.get("n_neighbors", 5))
    if name == "svm":
        return SVC(random_state=seed, kernel=m.get("kernel", "rbf"), C=m.get("C", 1.0))
    if name == "dt":
        return DecisionTreeClassifier(
            max_depth=m.get("max_depth", 5), min_samples_leaf=m.get("min_samples_leaf", 1),
            random_state=seed,
        )
    raise ValueError(f"Неизвестная модель: {name} ({'/'.join(MODELS)})")


def split_frames(df: pd.DataFrame, params: dict):
    """60/20/20, стратификация по целевой переменной, seed из конфига."""
    s = params["split"]
    y = df[TARGET]
    X = df.drop(columns=TARGET)
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=s["test_size"], random_state=s["random_state"], stratify=y
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tv, y_tv, test_size=s["val_size"], random_state=s["random_state"], stratify=y_tv
    )
    log.info("Выборки: train=%d val=%d test=%d", len(y_tr), len(y_val), len(y_test))
    return (X_tr, y_tr), (X_val, y_val), (X_test, y_test)


def prepare(df: pd.DataFrame, params: dict):
    """Кодирование цели -> split -> энкодеры и границы выбросов по train -> SMOTE."""
    df = encode_target(df)
    if df[TARGET].isna().any():
        log.warning("В целевой переменной %d пропусков, строки отброшены", int(df[TARGET].isna().sum()))
        df = df.dropna(subset=[TARGET])
    (X_tr, y_tr), (X_val, y_val), (X_test, y_test) = split_frames(df, params)

    X_tr, encoders = encode_categoricals(X_tr)
    X_val = apply_encoders(X_val, encoders)
    X_test = apply_encoders(X_test, encoders)

    o = params["outliers"]
    bounds = fit_outlier_bounds(X_tr, o["columns"], float(o.get("iqr_factor", 1.5)))
    for name, part in (("train", X_tr), ("val", X_val), ("test", X_test)):
        cleaned, counts = apply_outlier_bounds(part, bounds)
        total = sum(counts.values())
        if total:
            log.warning("Выбросы в %s: %s, заменены медианой train", name, counts)
        if name == "train":
            X_tr = cleaned
        elif name == "val":
            X_val = cleaned
        else:
            X_test = cleaned

    b = params["balancing"]
    log.info("Баланс train до SMOTE: %s", dict(y_tr.value_counts().sort_index()))
    if b["method"] == "smote":
        n_before = len(y_tr)
        X_tr, y_tr = SMOTE(
            k_neighbors=b.get("k_neighbors", 5), random_state=b.get("random_state", 42)
        ).fit_resample(X_tr, y_tr)
        log.info("SMOTE: train %d -> %d", n_before, len(y_tr))
    elif b["method"] != "none":
        raise ValueError(f"Неизвестный метод балансировки: {b['method']}")

    return (X_tr, y_tr), (X_val, y_val), (X_test, y_test), (encoders, bounds)


def scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate(y_true, X, model) -> tuple[dict, pd.Series]:
    y_pred = model.predict(X)
    y_score = scores(model, X)
    return (
        {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_score)),
        },
        y_pred,
    )


def fit_model(model, X_tr, y_tr, params: dict, tune: bool) -> tuple[object, dict | None]:
    if not tune:
        model.fit(X_tr, y_tr)
        return model, None
    if params["model"]["type"] != "rf":
        raise ValueError("--tune поддерживается только для rf")
    grid = GridSearchCV(
        RandomForestClassifier(random_state=params["split"]["random_state"]),
        {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
        },
        cv=3,
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid.fit(X_tr, y_tr)
    log.info("GridSearchCV: лучшие параметры %s (CV ROC-AUC %.4f)",
             grid.best_params_, grid.best_score_)
    return grid.best_estimator_, grid.best_params_


def save_artifacts(model, feature_columns, encoders, params, out: Path, models_dir: Path,
                   val: dict, test: dict, report_text: str) -> Path:
    model_type = params["model"]["type"]
    seed = params["model"].get("random_state", 42)
    metrics = {"model": model_type, "seed": seed,
               "val": {k: round(v, 4) for k, v in val.items()},
               "test": {k: round(v, 4) for k, v in test.items()},
               "n_train": params.get("_n_train"), "n_val": params.get("_n_val"),
               "n_test": params.get("_n_test")}
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "classification_report.txt").write_text(
        f"model={model_type} seed={seed}\n\n{report_text}", encoding="utf-8"
    )

    cm = confusion_matrix(params["_y_test"], params["_y_pred"])
    fig = plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion matrix ({model_type}, acc={test['accuracy']:.3f})")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    if hasattr(model, "feature_importances_"):
        pd.DataFrame({"feature": feature_columns, "importance": model.feature_importances_}) \
            .sort_values("importance", ascending=False) \
            .to_csv(out / "feature_importance.csv", index=False)

    model_path = models_dir / f"{model_type}_seed{seed}.pkl"
    clean_params = {k: v for k, v in params.items() if not k.startswith("_")}
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "encoders": encoders, "feature_columns": feature_columns,
                     "params": clean_params}, f)
    return model_path


# ------------------------------------------------------------------ запуск
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Обучение модели Lung Disease Detection")
    ap.add_argument("--params", default=str(ROOT / "params.yaml"))
    ap.add_argument("--set", action="append", default=[], help="section.key=value")
    # совместимость с ПЗ1: старые флаги переопределяют значения из params.yaml
    ap.add_argument("--data")
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int, help="n_estimators для rf / max_iter для logreg")
    ap.add_argument("--test-size", type=float)
    ap.add_argument("--no-smote", action="store_true")
    ap.add_argument("--tune", action="store_true", help="GridSearchCV для rf")
    ap.add_argument("--output-dir")
    ap.add_argument("--models-dir")
    ap.add_argument("--log-file")
    return ap.parse_args(argv)


def apply_legacy_flags(params: dict, a) -> dict:
    if a.data:
        params["data"]["path"] = a.data
    if a.model:
        params["model"]["type"] = a.model
    if a.seed is not None:
        params["split"]["random_state"] = a.seed
        params["model"]["random_state"] = a.seed
        params["balancing"]["random_state"] = a.seed
    if a.epochs is not None:
        params["model"]["n_estimators" if params["model"].get("type", "rf") == "rf" else "max_iter"] = a.epochs
    if a.test_size is not None:
        params["split"]["test_size"] = a.test_size
    if a.no_smote:
        params["balancing"]["method"] = "none"
    return params


def main(argv=None) -> None:
    a = parse_args(argv)
    params = apply_overrides(load_params(Path(a.params)), a.set)
    params = apply_legacy_flags(params, a)
    setup_logging(Path(a.log_file) if a.log_file else ROOT / "logs" / "train.log")

    data_path = resolve_path(params["data"]["path"])
    out = resolve_path(a.output_dir or params["run"]["output_dir"])
    models_dir = resolve_path(a.models_dir or params["run"]["models_dir"])
    out.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = params["tracking"]["mlflow_uri"]
    if tracking_uri.startswith("sqlite:///"):
        tracking_uri = "sqlite:///" + str(resolve_path(tracking_uri.replace("sqlite:///", "")))
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(params["tracking"]["experiment_name"])

    try:
        with mlflow.start_run() as run:
            mlflow.log_params({k: v for k, v in flatten("", params).items()
                               if not isinstance(v, (list, dict))})
            mlflow.set_tag("data_md5", data_version(data_path))
            mlflow.set_tag("git_commit", git_revision())

            df = load_dataset(data_path)
            log.info("Данные: %s — %d строк, %d столбцов", data_path.name, *df.shape)
            (X_tr, y_tr), (X_val, y_val), (X_test, y_test), (encoders, bounds) = prepare(df, params)

            feature_columns = X_tr.columns.tolist()
            model = build_model(params["model"], params["split"]["random_state"])
            log.info("Модель: %s", params["model"])
            model, best_params = fit_model(model, X_tr, y_tr, params, a.tune)
            if best_params:
                mlflow.set_tag("best_params", json.dumps(best_params, ensure_ascii=False))

            val, _ = evaluate(y_val, X_val, model)
            test, y_pred = evaluate(y_test, X_test, model)
            log.info("val: %s", {k: round(v, 4) for k, v in val.items()})
            log.info("test: %s", {k: round(v, 4) for k, v in test.items()})

            params["_n_train"], params["_n_val"], params["_n_test"] = len(y_tr), len(y_val), len(y_test)
            params["_y_test"], params["_y_pred"] = y_test, y_pred
            report_text = classification_report(y_test, y_pred, zero_division=0)
            model_path = save_artifacts(model, feature_columns, encoders, params, out,
                                        models_dir, val, test, report_text)

            mlflow.log_metrics({f"val_{k}": v for k, v in val.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
            mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
            mlflow.log_artifacts(str(out), artifact_path="results")
            log.info("Запуск MLflow: %s (эксперимент %s)",
                     run.info.run_id, params["tracking"]["experiment_name"])
            log.info("Модель сохранена: %s", model_path)
    except Exception:
        log.exception("Обучение завершилось ошибкой")
        raise


if __name__ == "__main__":
    main()
