#!/usr/bin/env bash
# ПЗ2: обучение по params.yaml. Флаги ПЗ1 сохранены и работают как переопределения.
#   bash run.sh [--model rf|logreg|knn|svm|dt] [--data PATH] [--seed N] [--epochs N]
#               [--output-dir DIR] [--set section.key=value] [--tune]
set -euo pipefail

cd "$(dirname "$0")"

MODEL=""; DATA=""; SEED=""; EPOCHS=""; OUTPUT_DIR=""; TUNE=""
SETS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --set) SETS+=(--set "$2"); shift 2 ;;
    --tune) TUNE="--tune"; shift ;;
    -h|--help)
      echo "Usage: bash run.sh [--model ...] [--data PATH] [--seed N] [--epochs N]"
      echo "                  [--output-dir DIR] [--set section.key=value] [--tune]"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

ARGS=()
[[ -n "$MODEL" ]] && ARGS+=(--model "$MODEL")
[[ -n "$DATA" ]] && ARGS+=(--data "$DATA")
[[ -n "$SEED" ]] && ARGS+=(--seed "$SEED")
[[ -n "$EPOCHS" ]] && ARGS+=(--epochs "$EPOCHS")
[[ -n "$OUTPUT_DIR" ]] && ARGS+=(--output-dir "$OUTPUT_DIR")
[[ ${#SETS[@]} -gt 0 ]] && ARGS+=("${SETS[@]}")

export MLFLOW_DISABLE_AGENT_HINT=1
mkdir -p logs

# если датасета нет (после git clone без dvc pull) — подсказка и синтетический sample
if [[ -z "$DATA" && ! -f "data/Lung Cancer Dataset.csv" ]]; then
  echo "data/Lung Cancer Dataset.csv не найден: выполните 'dvc pull'." >&2
  echo "Для быстрой проверки пайплайна используется синтетический data/sample.csv." >&2
  if [[ ! -f "data/sample.csv" ]]; then
    uv run python src/make_sample.py --output data/sample.csv --seed 42
  fi
  ARGS+=(--data "data/sample.csv")
fi

uv run python src/train.py "${ARGS[@]}" $TUNE
echo "Готово. Артефакты: results/, models/, logs/train.log"
