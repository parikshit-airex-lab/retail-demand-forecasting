# API image: Python 3.11 + the exact dependencies from uv.lock + our code.
# Data and models are NOT baked in: data is mounted at runtime and the
# champion model is downloaded from MLflow when the app starts.
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime, which the slim image does not include
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    MLFLOW_DISABLE_AGENT_HINT=1

# Dependencies first: Docker caches this layer and only re-installs when the lock file changes
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

COPY configs/ configs/
COPY src/ src/

# Don't run as root inside the container
RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
