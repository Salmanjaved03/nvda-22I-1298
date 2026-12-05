.PHONY: test train up down logs ps

PYTHON ?= python

test:
	$(PYTHON) -m pytest -v

train:
	$(PYTHON) -m src.ml.train --dataset $${DATASET_PATH:-/data/nvda.csv} --model-dir $${MODEL_DIR:-/evidence/models} --mlflow-uri $${MLFLOW_TRACKING_URI:-/evidence/mlflow.db} --manifest $${EVIDENCE_PATH:-/evidence}/model_manifest.json

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f

ps:
	docker compose ps
