IMAGE := bondengine:submission
PYTHON := python

.PHONY: run test bench verify-clean local-install local-test local-price local-bench clean

run:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/benchmarks:/app/benchmarks" $(IMAGE)

test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) pytest

bench:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/benchmarks:/app/benchmarks" $(IMAGE) python -m bondengine benchmark --out benchmarks/results.md

local-install:
	$(PYTHON) -m pip install -e ".[dev]"

local-test:
	PYTHONPATH=src $(PYTHON) -m pytest -q

local-price:
	PYTHONPATH=src $(PYTHON) -m bondengine price --bonds data/bonds.csv --curve data/curve.yaml

local-bench:
	PYTHONPATH=src $(PYTHON) -m bondengine benchmark --out benchmarks/results.md

verify-clean:
	@tmpdir=$$(mktemp -d); \
	trap 'rm -rf "$$tmpdir"' EXIT; \
	git archive --format=tar HEAD | tar -x -C "$$tmpdir" && \
	$(MAKE) -C "$$tmpdir" run

clean:
	rm -rf .pytest_cache .hypothesis results.csv build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
