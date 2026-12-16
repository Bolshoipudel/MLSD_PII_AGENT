# ДЗ №4. Сервис маскирования ПД

[Архитектура и замеры](../../docs/ml_system_design_doc.md#4-внедрение) · [CPU](results/cpu.json) · [GPU](results/cuda.json)

## Docker Compose

Команды выполняйте из корня проекта. Для запуска на CPU нужны Docker с Compose v2
и доступ к интернету при первой сборке. Проверено в WSL2 с Docker Desktop.

```bash
docker compose up --wait
```

Контейнер `weights` скачивает с Hugging Face только недостающие файлы исходного Guard
в `models/guard-uni` (до 594 МиБ) и завершает работу. Контейнер `detector` проверяет
контрольные суммы, загружает модель и выполняет пробный запрос. Команда завершается,
когда `/ready` подтверждает готовность.

| Вариант запуска | Команда из корня проекта |
|---|---|
| GPU | `docker compose -f compose.yaml -f compose.gpu.yaml up --wait` |
| CPU с обеими версиями | `docker compose -f compose.yaml -f compose.trained.yaml up --wait` |
| GPU с обеими версиями | `docker compose -f compose.yaml -f compose.gpu.yaml -f compose.trained.yaml up --wait` |

Для GPU нужен [доступ Docker к видеокарте NVIDIA](https://docs.docker.com/compose/how-tos/gpu-support/).
Для двух версий нужны [веса ДЗ №3](../hw3/README.md#дообучение-и-оценка) в
`runs/hw3-local/final/checkpoints/final` и манифест `runs/hw3-local/final/checkpoint.json`.
Переменная `PII_BASE_DIR` задаёт каталог исходного Guard, `PII_TRAINED_DIR` — каталог с `checkpoint.json`.

Compose собирает недостающие образы. С готовыми образами и весами сервис запускается
без интернета. После изменения кода добавьте `--build`, например `docker compose up --build --wait`.
Если Docker Desktop завис после распаковки образа, проверьте в `docker image ls`,
что оба образа проекта собраны. В этом случае прервите сборку и повторите запуск
с `up --no-build --wait`.

Если порт занят, задайте `PII_PORT`, например `PII_PORT=8001 docker compose up --wait`.
Если запуск не удался, посмотрите `docker compose logs weights detector`. При несовпадении
хешей исходной модели укажите пустой каталог в `PII_BASE_DIR` и повторите запуск.
Загрузчик сохраняет существующие файлы. Для остановки выполните `docker compose down`.

## Проверка сервиса

После загрузки модели откройте [Swagger UI](http://127.0.0.1:8000/docs)
или отправьте запрос из терминала.

```bash
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"text":"Почта для связи demo@example.org."}'
```

В `masked_text` ожидается `Почта для связи [EMAIL].` Границы `[start, end)` относятся
к исходному тексту. Используйте синтетические или обезличенные сообщения.

## Две версии детектора

После запуска с обеими версиями активен исходный детектор. Переключитесь
на дообученную модель и верните исходный детектор.

```bash
curl -fsS http://127.0.0.1:8000/policy/switch -H 'Content-Type: application/json' \
  -d '{"policy":"finetuned"}'
curl -fsS http://127.0.0.1:8000/policy
curl -fsS http://127.0.0.1:8000/policy/rollback -d '{}'
```

## Запуск на CPU

Для запуска без Docker нужен [uv](https://docs.astral.sh/uv/) в Linux или WSL.
Файлы исходного Guard занимают около 594 МиБ. Если они уже есть в `models/guard-uni`,
пропустите `hf download`.

```bash
ENV_DIR=runs/hw4-cpu
PY="$ENV_DIR/bin/python"
UV_PROJECT_ENVIRONMENT="$ENV_DIR" uv sync --locked --no-dev --inexact --python 3.12
uv pip install --python "$PY" --torch-backend cpu -r src/pii_improver/detector/requirements.txt \
  -c experiments/hw3/results/cuda-constraints.txt torch==2.15.0
"$ENV_DIR/bin/hf" download hivetrace/gliner-guard-uniencoder \
  --revision 5644cdb7c953463fa3a370e76617c03c2dd29f92 --local-dir models/guard-uni \
  --include config.json encoder_config/config.json model.safetensors tokenizer.json tokenizer_config.json
"$PY" -m src.pii_improver.service --capacity 1
```

## Две версии через uv

Остановите предыдущий сервер. В [окружении ДЗ №3](../hw3/README.md#окружение-и-исходная-модель)
нужны [итоговые веса](../hw3/README.md#дообучение-и-оценка) и манифест
`runs/hw3-local/final/checkpoint.json`.

```bash
PY=runs/hw3-venv/bin/python
UV_PROJECT_ENVIRONMENT=runs/hw3-venv uv sync --locked --no-dev --inexact
"$PY" -m src.pii_improver.service --device cuda --capacity 8 \
  --trained runs/hw3-local/final/checkpoints/final
```

На CPU можно использовать окружение из раздела «Запуск на CPU» с параметрами
`--device cpu --capacity 1`.

## Нагрузочный тест

Нужны обе версии, окружение из предыдущего раздела и [подготовленный opt_train](../../data/README.md#воспроизведение).
Для подготовки данных достаточно команд из блока «Разработка». Скрипт сам запускает
сервис на свободном порту и останавливает его после теста.
Для короткой проверки добавьте `--requests 48`. Для повтора укажите новые пути `--out`.

```bash
"$PY" -m experiments.hw4.load_test --device cuda --out runs/hw4/cuda.json
"$PY" -m experiments.hw4.load_test --device cpu --out runs/hw4/cpu.json
uv run --locked --extra eda python -m experiments.hw4.plot --results runs/hw4 --out runs/hw4/load.png
```

График можно построить по опубликованным отчётам без весов и данных.

```bash
uv run --locked --extra eda python -m experiments.hw4.plot
```
