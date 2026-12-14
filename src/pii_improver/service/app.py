import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from time import process_time

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi_offline import FastAPIOffline
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .runtime import BusyError, Runtime, load_policies
from .schemas import Error, Message, PolicyState, Prediction, Switch

INVALID = {"model": Error, "description": "Недопустимый формат запроса"}


def create_app(base=Path("models/guard-uni"), trained=None, device="cpu", capacity=32):
    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="guard") as worker:
            policies = await asyncio.get_running_loop().run_in_executor(
                worker, load_policies, base, trained, device
            )
            app.state.runtime = Runtime(policies, worker, capacity)
            yield
            app.state.runtime = None

    app = FastAPIOffline(
        title="Маскирование ПД",
        lifespan=lifespan,
        static_url="/swagger",
        swagger_ui_parameters={"validatorUrl": None, "defaultModelsExpandDepth": -1},
        openapi_tags=[{"name": name} for name in ("Детектор", "Версии", "Состояние сервиса")],
        redoc_url=None,
        description=(
            "Откройте **POST /predict**, нажмите **Try it out**, затем **Execute**. "
            "Используйте синтетические или обезличенные сообщения."
        ),
    )
    app.state.runtime = None
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and origin != f"http://{request.headers.get('host')}":
                return JSONResponse({"detail": "Недопустимый источник"}, status_code=403)
            length = request.headers.get("content-length", "")
            if not length.isdecimal() or "transfer-encoding" in request.headers:
                return JSONResponse({"detail": "Нужен Content-Length"}, status_code=411)
            if len(length) > 5 or int(length) > 65536:
                return JSONResponse({"detail": "Слишком большой запрос"}, status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, exc):
        return JSONResponse({"detail": "Проверьте поля и длину сообщения"}, status_code=422)

    def runtime() -> Runtime:
        if app.state.runtime is None:
            raise HTTPException(503, "Модель не готова")
        return app.state.runtime

    @app.get("/health", tags=["Состояние сервиса"], summary="Состояние процесса")
    async def health():
        return {"status": "ok"}

    @app.get("/ready", tags=["Состояние сервиса"], summary="Готовность моделей и занятые слоты")
    async def ready():
        service = runtime()
        peak_bytes, gpu = 0, None
        if device == "cuda":
            import torch

            peak_bytes = torch.cuda.max_memory_allocated()
            gpu = torch.cuda.get_device_name()
        return {
            "ready": True,
            "device": device,
            "gpu": gpu,
            "pid": os.getpid(),
            "capacity": service.capacity,
            "in_flight": service.in_flight,
            "cpu_seconds": process_time(),
            "peak_cuda_bytes": peak_bytes,
        }

    @app.post(
        "/predict",
        tags=["Детектор"],
        summary="Замаскировать ПД в сообщении",
        description=(
            "До 4 096 символов. Границы [start, end) относятся к исходному тексту. "
            "Если детектор пропустил ПД, они останутся в ответе."
        ),
        responses={
            413: {"model": Error, "description": "Тело запроса больше 64 КиБ"},
            422: INVALID,
            429: {"model": Error, "description": "Очередь заполнена"},
            500: {"model": Error, "description": "Ошибка детектора"},
        },
    )
    async def predict(message: Message) -> Prediction:
        service = runtime()
        try:
            return await service.predict(message.text)
        except BusyError:
            raise HTTPException(429, "Очередь заполнена", headers={"Retry-After": "1"}) from None
        except Exception:
            # Исключение модели может содержать исходное сообщение.
            raise HTTPException(500, "Ошибка обработки сообщения") from None

    @app.get("/policy", tags=["Версии"], summary="Активная политика и доступные веса")
    async def policy() -> PolicyState:
        return runtime().state()

    @app.post(
        "/policy/switch",
        tags=["Версии"],
        summary="Выбрать заранее загруженную версию",
        responses={409: {"model": Error, "description": "Версия не загружена"}, 422: INVALID},
    )
    async def switch(body: Switch) -> PolicyState:
        try:
            return runtime().switch(body.policy)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post(
        "/policy/rollback",
        tags=["Версии"],
        summary="Вернуть предыдущую версию",
        responses={409: {"model": Error, "description": "Нет предыдущей версии"}},
    )
    async def rollback() -> PolicyState:
        try:
            return runtime().rollback()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None

    return app
