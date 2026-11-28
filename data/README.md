# Данные

Основной датасет — `data/Lung Cancer Dataset.csv` (5000 строк, 18 колонок). Подключён к DVC:
сам файл в Git не попадает (`.gitignore`: `data/*.csv`), в репозитории лежит только
`Lung Cancer Dataset.csv.dvc` с md5. Восстановление: `uv run dvc pull`.

Схема колонок: `AGE GENDER SMOKING FINGER_DISCOLORATION MENTAL_STRESS
EXPOSURE_TO_POLLUTION LONG_TERM_ILLNESS ENERGY_LEVEL IMMUNE_WEAKNESS
BREATHING_ISSUE ALCOHOL_CONSUMPTION THROAT_DISCOMFORT OXYGEN_SATURATION
CHEST_TIGHTNESS FAMILY_HISTORY SMOKING_FAMILY_HISTORY STRESS_IMMUNE
PULMONARY_DISEASE (YES/NO)`. Пропусков нет, классы: NO 2963 / YES 2037.

Версия v1 (ветка `master`) — 5000 строк, md5 `a46c80fedbbc…`.
Версия v2 (ветка `data-v2`) — когорта 40+, 4122 строки, md5 `6dd3ec4f2fff…`
(создаётся `scripts/make_data_v2.py`).

Если данных нет (например, после `git clone` без `dvc pull`), `run.sh` предупредит и
откатится на синтетический `data/sample.csv` — 500 строк той же схемы
(`src/make_sample.py`).
