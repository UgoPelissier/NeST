# The CI checks, to run locally before pushing (see .github/workflows/ci.yml).
PYTHON ?= python

.PHONY: install lint test ci

install:  # editable install with the dev tools (install torch first)
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check .

test:  # always on CPU, as in the CI
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -m pytest

ci: lint test
