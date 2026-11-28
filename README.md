# ПЗ2. Воспроизводимые эксперименты ML (DVC + MLflow) — продолжение Ml_lung_Cancer

Практическая работа № 2 по дисциплине «Выбор и построение стека технологий разработки
сервисов искусственного интеллекта в здравоохранении». Продолжает проект первой практики
([Ml_lung_Cancer](https://github.com/Kusanagi-hub/Ml_lung_Cancer)): пайплайн
классификации лёгочных заболеваний по таблице симптомов (`Lung Cancer Dataset`,
5000 строк, 17 признаков + цель `PULMONARY_DISEASE`).

Что добавлено к проекту ПЗ1:

* данные под управлением **DVC** (в Git — только `.dvc`-указатели, версии v1 и v2);
* параметры обучения вынесены в **`params.yaml`** (вместо `configs/config.yaml`);
* прогоны пишутся в **MLflow** (SQLite): параметры, метрики, модель, тег версии данных;
* журнал обучения **`logs/train.log`** через стандартный `logging` (INFO/WARNING/ERROR);
* **ruff** (`ruff.toml`) и **8 тестов pytest** (`tests/test_pipeline.py`);
* предобработка без утечки: границы выбросов и энкодеры считаются только по train.

## Структура

```
params.yaml            все параметры эксперимента (данные, split, модель, SMOTE, трекинг)
src/train.py           обучение по params.yaml: split -> выбросы -> SMOTE -> MLflow
src/predict.py         инференс сохранённой модели (bundle .pkl)
src/utils.py           загрузка, кодирование, границы выбросов по train
src/logging_setup.py   настройка logging (stdout + logs/train.log)
src/make_sample.py     синтетический sample той же схемы (500 строк)
tests/test_pipeline.py 8 тестов: данные, split, выбросы, SMOTE, предсказания
scripts/make_data_v2.py    версия данных 2 (когорта 40+) для ветки data-v2
scripts/build_report.py    сборка отчёта .docx (и .pdf через LibreOffice)
data/                  датасеты (в Git только .dvc-указатель и README)
models/, results/      артефакты прогонов (не версионируются)
logs/, mlflow.db       журнал и база трекинга (не версионируются)
run.sh                 запуск одной командой; флаги ПЗ1 сохранены
```

## Установка

```bash
uv sync                 # окружение по uv.lock, включая dev-группу (dvc, mlflow, ruff, pytest)
uv run dvc pull         # данные из локального remote в DVC-кэш
```

`dvc remote` — локальный каталог `/home/hermes/dvc_storage` (`.dvc/config`); при переносе
на другую машину remote меняется одной командой `dvc remote modify local url <путь|s3://…>`.

## Запуск

```bash
uv run python src/train.py                    # лучший конфиг из params.yaml
uv run python src/train.py --set model.n_estimators=200 --set model.max_depth=10
bash run.sh --model rf --seed 42 --epochs 100 # обёртка, флаги ПЗ1 работают как оверрайды
```

Просмотр экспериментов:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Проверки:

```bash
uv run ruff check src tests scripts
uv run pytest -q
```

## Версии данных (DVC)

| Версия | Ветка | md5 | Строк | Что изменено |
|---|---|---|---|---|
| v1 | `master` | `a46c80fedbbc…` | 5000 | исходный набор |
| v2 | `data-v2` | `6dd3ec4f2fff…` | 4122 | когорта 40+ (отброшено 878 наблюдений) |

Переключение версии: `git checkout data-v2 && dvc checkout`, возврат — `git checkout master
&& dvc checkout`. Обе версии выгружены в remote, поэтому работают и из чистого клона.

## Результаты (данные v1)

| Эксп. | Деревьев | max_depth | min leaf | val ROC-AUC | val acc | test ROC-AUC |
|---|---|---|---|---|---|---|
| №1 | 100 | — | 4 | 0,9210 | 0,9000 | 0,9219 |
| №2 | 200 | 10 | 1 | 0,9197 | 0,8880 | 0,9211 |
| №3 | 400 | 20 | 1 | 0,9188 | 0,8930 | 0,9217 |

Лучший — №1; именно его значения зафиксированы в `params.yaml`. Тот же конфиг на версии v2
(когорта 40+) даёт val ROC-AUC 0,8938 и test 0,9265 — версии различимы в MLflow по тегу
`data_md5`.

## Отчёт

`Отчёт_ПЗ2_Воспроизводимые_эксперименты.docx` / `.pdf` (9 страниц) — титул РТУ МИРЭА,
6 частей по заданию, таблица экспериментов, рисунок, листинги. Пересборка:

```bash
uv run python scripts/build_report.py
soffice --headless --convert-to pdf "Отчёт_ПЗ2_Воспроизводимые_эксперименты.docx"
```

## Отличия от ПЗ1

* `configs/config.yaml` заменён на `params.yaml` — один источник значений по умолчанию;
* выбросы чистятся после разбиения и только по статистике train (в ПЗ1 — до разбиения,
  это была утечка); энкодеры также обучаются на train;
* появились валидационная выборка (60/20/20), ROC-AUC и матрица ошибок на тесте;
* добавлены MLflow, логирование в файл, ruff и тесты.

## Ограничения

MLflow и DVC-remote локальные: совместный доступ к экспериментам и удалённое хранение данных
не настроены (нужны MLflow-сервер и S3/SSH-remote). Пайплайн не описан стадиями `dvc.yaml`,
поэтому `dvc repro` пока не воспроизводит обучение одной командой.
