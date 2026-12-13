.PHONY: install test lint format typecheck check

install:
	python -m pip install -e '.[dev,kaggle]'

test:
	pytest

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy src/gpu_fabric

check: lint test
