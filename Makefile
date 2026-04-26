PYTHON := python3
PIP    := pip3

.PHONY: install test lint format build run clean setup

install:
	$(PIP) install -e packages/common
	$(PIP) install -r requirements-dev.txt
	$(PIP) install -r projects/nova/requirements.txt
	$(PIP) install -r projects/flavor_scoring/requirements.txt
	pre-commit install

test:
	pytest projects/ -v --tb=short

test-%:
	pytest projects/$*/test_*.py -v

lint:
	ruff check .
	mypy projects/ packages/ --ignore-missing-imports

format:
	ruff format .
	ruff check --fix .

build:
	docker-compose build

run:
	docker-compose up

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -name "*.pyc" -delete
	find . -name "*.egg-info" -exec rm -rf {} +

setup: install
	@echo "Firetail dev environment ready."
	@echo "  make run   — start all services"
	@echo "  make test  — run all tests"
