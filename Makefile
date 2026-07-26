# Developer entry points. Run `make help` for the list.
# Override the interpreter with e.g. `make test PYTHON=.venv/bin/python`.

PYTHON ?= python3

.DEFAULT_GOAL := help
.PHONY: help install install-dev lint test cov data train export serve smoke hooks clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install runtime dependencies
	$(PYTHON) -m pip install -r requirements.txt

install-dev: ## Install runtime + dev dependencies
	$(PYTHON) -m pip install -r requirements-dev.txt

hooks: ## Install the pre-commit git hooks
	$(PYTHON) -m pre_commit install

lint: ## Static checks (ruff)
	$(PYTHON) -m ruff check .

test: ## Run the unit tests
	$(PYTHON) -m pytest

cov: ## Run the unit tests with a coverage report
	$(PYTHON) -m pytest --cov --cov-report=term-missing

data: ## Generate the synthetic dataset into data/generated/
	$(PYTHON) -m data.dataset_generator

train: ## Train the model (writes checkpoints/best_model.pt)
	$(PYTHON) -m training.trainer

export: ## Export checkpoints/best_model.pt to hf_export/ (ONNX) and verify it
	$(PYTHON) export_to_hf.py --verify

serve: ## Start the demo server on http://localhost:7860
	$(PYTHON) server.py

smoke: ## End-to-end check: data -> 1 training epoch -> ONNX export
	$(PYTHON) -m data.dataset_generator
	$(PYTHON) -c "from training.config import CONFIG; from training.trainer import Trainer; Trainer({**CONFIG, 'epochs': 1}).train()"
	$(PYTHON) export_to_hf.py --verify

clean: ## Remove caches and coverage output (keeps checkpoints/ and hf_export/)
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache -o -name htmlcov \) -prune -exec rm -rf {} +
	rm -f .coverage coverage.xml
