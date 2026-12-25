FROM python:3.12-slim-bookworm AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

FROM base AS weights
COPY experiments/hw3/protocol.json experiments/hw3/
COPY src/pii_improver/detector/config.json src/pii_improver/detector/
COPY experiments/hw4/fetch_model.py experiments/hw4/
ENTRYPOINT ["python", "-m", "experiments.hw4.fetch_model"]

FROM base AS detector
RUN pip install --no-cache-dir uv==0.11.8
COPY pyproject.toml uv.lock ./
COPY src/pii_improver/detector/requirements.txt experiments/hw3/results/cuda-constraints.txt ./
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
ARG DEVICE=cpu
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$DEVICE" = cpu ]; then export UV_TORCH_BACKEND=cpu; fi && \
    uv pip install -r requirements.txt -c cuda-constraints.txt torch && \
    uv pip check && \
    .venv/bin/python -c 'import os, torch; assert os.environ["DEVICE"] == ("cuda" if torch.version.cuda else "cpu")'
COPY experiments/hw3/artifacts.py experiments/hw3/protocol.json experiments/hw3/
COPY src/ src/
ENV PATH="/app/.venv/bin:$PATH" HOME=/tmp
USER 10001:10001
ENTRYPOINT ["python", "-m", "src.pii_improver.service", "--host", "0.0.0.0"]
