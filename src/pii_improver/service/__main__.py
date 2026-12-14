import argparse
import os
from importlib.util import find_spec
from pathlib import Path

import uvicorn

from .app import create_app


def main():
    parser = argparse.ArgumentParser(
        prog="python -m src.pii_improver.service",
        description="Локальный HTTP-сервис маскирования ПД",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--base", type=Path, default=Path("models/guard-uni"), help="Каталог исходного Guard"
    )
    parser.add_argument(
        "--trained",
        type=Path,
        default=os.getenv("PII_TRAINED"),
        help="Каталог checkpoints/final из ДЗ №3",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Устройство")
    parser.add_argument("--host", default="127.0.0.1", help="Адрес для запуска сервиса")
    parser.add_argument("--port", type=int, default=8000, help="Порт сервиса")
    parser.add_argument(
        "--capacity", type=int, default=32, help="Лимит запросов в работе и очереди"
    )
    args = parser.parse_args()
    if args.capacity < 1:
        parser.error("--capacity должен быть положительным")
    for path in (args.base, args.trained):
        if path is not None and not (path / "model.safetensors").is_file():
            parser.error(f"Нет весов в {path}. Инструкция в experiments/hw4/README.md")
    if not find_spec("torch") or not find_spec("gliner2"):
        parser.error("Нужны torch и gliner2. Установка описана в experiments/hw4/README.md")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    app = create_app(args.base, args.trained, args.device, args.capacity)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
