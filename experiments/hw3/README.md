# ДЗ №3. Сравнение исходного и дообученного Guard

В [дизайн-доке](../../docs/ml_system_design_doc.md#24-результаты-обучения-и-оценки-детектора-дз-3)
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
PII-Bench. Для отдельных оценок на domain и entity передайте путь к командному репозиторию
с артефактами того же прогона:

```bash
python3 experiments/hw3/score.py --team-root ../self-improving-pii
```

Нужны экспорт разметки data/processed/guard_independent_v1/hivetrace_evaluation.jsonl
и файлы guard_regex_before.jsonl и guard_regex_after.jsonl из runs/guard-independent-hivetrace-v1/.
Скрипт сверяет их SHA-256, сопоставляет записи по ID и считает точные совпадения типа и границ.
Сумма счётчиков двух срезов должна совпасть с опубликованным результатом.

## Воспроизведение обучения

В командном репозитории на указанном коммите подготовьте данные, окружение и исходные веса
по инструкции guard_independent/README.md. Для подготовки нужны train.jsonl и val.jsonl
командного разбиения benchmark_merge_v3. Используется публичный Guard Uni ревизии
5644cdb7c953463fa3a370e76617c03c2dd29f92. Из корня командного репозитория на машине
с CUDA запустите:

```bash
bash experiments/detector/guard_independent/run_gpu.sh
bash experiments/detector/guard_independent/evaluate_gpu.sh
```

Первая команда обучает модель, вторая запускает оба детектора на одинаковых сообщениях.
Для нового прогона сравнивайте его собственные предсказания и разметку. Скрипт в этом
каталоге проверяет именно опубликованный прогон.

## Запуск детектора в этом репозитории

Код запуска находится в src/pii_improver/detector/. Guard, гибрид и фиксированные правила перенесены из
[пакета детектора командной ветки dev](https://github.com/Vladislav0802/self-improving-pii/tree/049e40b496e9cb760484db6f606b64968bc0d606/src/pii_improver/detector).
Таблица метрик выше относится к зафиксированному прогону guard_independent.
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

Оба варианта сверяют SHA-256 весов с опубликованным манифестом и по умолчанию работают
на CPU. Для GPU передайте --device cuda или --device mps. Каталог final берётся из
runs/guard-independent-v1/checkpoints/ на машине обучения.
