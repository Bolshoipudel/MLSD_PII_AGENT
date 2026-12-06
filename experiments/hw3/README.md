# ДЗ №3. Сравнение исходного и дообученного Guard

В [дизайн-доке](../../docs/ml_system_design_doc.md#24-результаты-обучения-и-оценки-детектора)
приведены результаты штатного гибрида Guard + regex до и после дообучения.
Использован [командный эксперимент guard_independent](https://github.com/Vladislav0802/self-improving-pii/tree/6c1ba5a41a692a996d01c68baff9c8d874ebd23b/experiments/detector/guard_independent).
Три JSON-файла скопированы без изменений из его каталога results.
training-manifest.json фиксирует состав выборок, параметры и хеши входных файлов,
checkpoint.json — SHA-256 дообученных весов, hivetrace-replay.json — счётчики ошибок
и контрольные суммы предсказаний. Веса и исходные тексты хранятся отдельно.

## Проверка результатов

Из корня этого репозитория запустите:

```bash
python3 experiments/hw3/score.py
```

Команда пересчитывает строгие micro-F1 и micro-F2 по сохранённым TP, FP и FN для всего
PII-Bench.

## Подготовка данных

Все команды выполняются из корня этого репозитория. Для проверки опубликованной таблицы
достаточно стандартного Python. Для подготовки из исходных CSV и Parquet нужен PyArrow.

```bash
python3 -m scripts.data.download --scope all
uv run --isolated --no-project --python 3.12 --with 'pyarrow>=18,<27' python -m experiments.hw3.prepare
```

Если исходники уже есть, передайте `prepare --source-dir /путь/к/исходникам`.
В каталоге ожидаются `redmadrobot/test.csv`, `hivetrace/domain.parquet` и
`hivetrace/entity.parquet`. Список номеров строк RedMadRobot фиксирует разбиение и порядок
опубликованного эксперимента. Генератор добавляет 1 250 синтетических примеров с seed 42.
Обучение использует 3 238 документов, валидация — 427. Экспорт PII-Bench сохраняет границы
разметки и исходные срезы 1 810 сообщений.

Команда создаёт `data/processed/guard_independent_v1/` и сверяет SHA-256 всех трёх JSONL
с опубликованными манифестами. Если готовые файлы уже есть, можно сразу перейти к обучению.

## Дообучение и оценка

На машине обучения подготовьте окружение Python 3.12 и укажите путь к полному исходному
снимку `hivetrace/gliner-guard-uniencoder` ревизии `5644cdb7c953463fa3a370e76617c03c2dd29f92`.
Для локального снимка нужны веса, конфигурация и токенизатор.

```bash
mkdir -p runs
uv venv --python 3.12 runs/hw3-venv
source runs/hw3-venv/bin/activate
uv pip install -r src/pii_improver/detector/requirements.txt
BASE=models/guard-uni
DATA=data/processed/guard_independent_v1
RUN=runs/guard-independent-v1
```

При необходимости исходный снимок можно получить командой
`hf download hivetrace/gliner-guard-uniencoder --revision 5644cdb7c953463fa3a370e76617c03c2dd29f92 --local-dir "$BASE" --exclude 'best/*' 'final/*' 'checkpoint-*/*'`.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m experiments.hw3.train --data "$DATA/train.jsonl" --base "$BASE" --out "$RUN" --device cuda
python -m experiments.hw3.evaluate --data "$DATA/redmadrobot_validation.jsonl" \
  --base "$BASE" --trained "$RUN/checkpoints/final" --out runs/hw3-validation --device cuda
python -m experiments.hw3.evaluate --data "$DATA/hivetrace_evaluation.jsonl" \
  --base "$BASE" --trained "$RUN/checkpoints/final" --out runs/hw3-pii-bench --device cuda
```

Тренер сверяет хеши обучающего файла и исходных весов. Как в опубликованном прогоне,
используются seed 42, три эпохи, batch size 1 и накопление градиента на 8 шагах.
Для проверки одного шага оптимизатора передайте `--smoke` и отдельный `--out`.
У каждой команды должен быть новый выходной каталог.

Оценка запускает один и тот же Guard + regex с двумя чекпойнтами. В выходном каталоге
появятся `guard_regex_before.jsonl`, `guard_regex_after.jsonl` и `comparison.json`
с хешами весов и данных, TP, FP, FN, strict micro-F1 и micro-F2. Для PII-Bench отчёт
содержит `domain`, `entity` и `all`. Основная метрика дизайн-дока — `metrics.after.domain.f2`
в сравнении с `metrics.before.domain.f2`. Это метрики нового запуска.

## Запуск детектора в этом репозитории

Код запуска находится в src/pii_improver/detector/. Guard, гибрид и фиксированные правила перенесены из
[пакета детектора командной ветки dev](https://github.com/Vladislav0802/self-improving-pii/tree/049e40b496e9cb760484db6f606b64968bc0d606/src/pii_improver/detector).
Таблица метрик в дизайн-доке относится к зафиксированному прогону guard_independent.
Он загружает Guard, обрабатывает перекрывающиеся окна, объединяет компоненты адресов
и добавляет regex-срабатывания на свободных участках текста. Словарь типов и правила
лежат рядом с кодом. Вход — текст в stdin, выход — JSON со списком сущностей;
start и end задают границы в символах исходного текста, end не включён.

Из корня проекта запустите исходный Guard на тестовом сообщении:

```bash
echo 'Контакт для теста: demo@example.org' | uv run --isolated --no-project --python 3.12 \
  --with-requirements src/pii_improver/detector/requirements.txt python -m src.pii_improver.detector
```

При первом запуске скачивается зафиксированная ревизия исходной модели. Для работы
без загрузки передайте локальный каталог модели через --checkpoint.
Для дообученного варианта укажите полный каталог final с весами, конфигурацией и токенизатором:

```bash
echo 'Контакт для теста: demo@example.org' | uv run --isolated --no-project --python 3.12 \
  --with-requirements src/pii_improver/detector/requirements.txt python -m src.pii_improver.detector \
  --variant finetuned --checkpoint models/guard-independent/final
```

Для чекпойнта собственного прогона передайте
`--variant finetuned --checkpoint "$RUN/checkpoints/final" --weights-manifest "$RUN/checkpoint.json"`.
По умолчанию CLI сверяет веса с манифестом опубликованного прогона и работает на CPU.
Для GPU передайте `--device cuda` или `--device mps`.
