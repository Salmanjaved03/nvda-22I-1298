FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    make \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml Makefile ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src ./src
COPY tests ./tests
COPY data ./data
COPY .dvc ./.dvc
COPY dvc_store ./dvc_store
COPY evidence/models ./evidence/models
COPY evidence/model_manifest.json ./evidence/model_manifest.json
COPY evidence/data_versions.json ./evidence/data_versions.json

RUN mkdir -p /evidence

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -sf http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.app:get_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
