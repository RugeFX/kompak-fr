.PHONY: setup run test lint docker-run

setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -e '.[dev]'
	.venv/bin/python scripts/download_models.py

run:
	@if [ -f .env ]; then \
		.venv/bin/uvicorn app.main:app --reload --env-file .env; \
	else \
		.venv/bin/uvicorn app.main:app --reload; \
	fi

test:
	.venv/bin/pytest

lint:
	.venv/bin/ruff check .

docker-run:
	docker compose up --build
