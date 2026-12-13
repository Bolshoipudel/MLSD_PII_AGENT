# ДЗ №3. Сравнение исходного и дообученного Guard

Выборки и результаты — в [разделе 2.4 дизайн-дока](../../docs/ml_system_design_doc.md#24-результаты-обучения-и-оценки-детектора).
Запускайте команды из корня проекта в одном терминале.

## Проверка результатов

Для пересчёта метрик из [готовых отчётов](results/) достаточно Python 3.12.

```bash
python3 experiments/hw3/score.py
```

Для [95%-го доверительного интервала прироста F2 на PII-Bench/domain](results/pii_bench.json)
оценщик 2 000 раз выбирает группы сообщений с возвращением внутри каждого сценария.
В каждом повторе обе версии детектора получают одну и ту же выборку.

## Подготовка данных

Если данные ДЗ №2 уже подготовлены, начните с `scripts.data.verify`.
При повторном запуске пропустите `experiments.hw3.prepare` для уже созданных выборок.

```bash
uv sync --locked --extra eda
uv run --locked --extra eda python -m scripts.data.download
uv run --locked --extra eda python -m scripts.data.prepare
uv run --locked --extra eda python -m scripts.data.verify
uv run --locked --extra eda python -m experiments.hw3.prepare
uv run --locked --extra eda python -m experiments.hw3.audit
```

## Окружение и исходная модель

Команды рассчитаны на Linux x86_64 с CUDA. При повторном обучении укажите новый каталог `RUN`.

```bash
mkdir -p runs
uv venv --python 3.12 runs/hw3-venv
PY=runs/hw3-venv/bin/python
uv pip install --python "$PY" -r src/pii_improver/detector/requirements.txt \
  -c experiments/hw3/results/cuda-constraints.txt torch==2.15.0
BASE=models/guard-uni
DATA=data/processed/hw3/development
RUN=runs/hw3-local
runs/hw3-venv/bin/hf download hivetrace/gliner-guard-uniencoder \
  --revision 5644cdb7c953463fa3a370e76617c03c2dd29f92 --local-dir "$BASE" \
  --include config.json encoder_config/config.json model.safetensors tokenizer.json tokenizer_config.json
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
```

## Дообучение и оценка

```bash
# Пробный шаг на двух документах
"$PY" -m experiments.hw3.train --data "$DATA/fit.jsonl" --base "$BASE" --out "$RUN/smoke" --smoke

# Дообучение на части opt_train и проверка на отложенных сообщениях
"$PY" -m experiments.hw3.train --data "$DATA/fit.jsonl" --base "$BASE" --out "$RUN/fit"
"$PY" -m experiments.hw3.evaluate --data "$DATA/validation.jsonl" \
  --base "$BASE" --trained "$RUN/fit/checkpoints/final" --out "$RUN/validation"

# Дообучение с исходных весов на всём opt_train и проверка на golden
"$PY" -m experiments.hw3.train --data "$DATA/final.jsonl" --base "$BASE" --out "$RUN/final"
"$PY" -m experiments.hw3.evaluate --data data/processed/development/golden.jsonl \
  --base "$BASE" --trained "$RUN/final/checkpoints/final" --out "$RUN/golden"
```

Подготовьте PII-Bench только после фиксации итоговых весов и правил.

```bash
uv run --locked --extra eda python -m scripts.data.download --scope evaluation
uv run --locked --extra eda python -m experiments.hw3.prepare --scope evaluation
"$PY" -m experiments.hw3.evaluate --data data/processed/hw3/evaluation/pii_bench.jsonl \
  --base "$BASE" --trained "$RUN/final/checkpoints/final" --out "$RUN/pii_bench"
python3 experiments/hw3/score.py --report "$RUN/pii_bench/comparison.json"
python3 -m experiments.hw3.audit --benchmark-results "$RUN/pii_bench"
```

## Запуск детектора в этом репозитории

Для исходного детектора достаточно [окружения и исходной модели](#окружение-и-исходная-модель).
Вторая команда использует веса после дообучения.

```bash
echo 'Контакт для теста: demo@example.org' | "$PY" -m src.pii_improver.detector --checkpoint "$BASE"
echo 'Контакт для теста: demo@example.org' | "$PY" -m src.pii_improver.detector \
  --variant finetuned --checkpoint "$RUN/final/checkpoints/final" \
  --weights-manifest "$RUN/final/checkpoint.json"
```

По умолчанию детектор работает на CPU. В выходном JSON границы сущностей
`[start, end)` указаны в символах исходного текста.
