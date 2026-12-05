IMAGE := bondengine:submission

.PHONY: run test bench verify-clean clean

run:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/benchmarks:/app/benchmarks" $(IMAGE)

test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) pytest

bench:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/benchmarks:/app/benchmarks" $(IMAGE) python -m bondengine benchmark --out benchmarks/results.md

verify-clean:
	@tmpdir=$$(mktemp -d); \
	trap 'rm -rf "$$tmpdir"' EXIT; \
	git archive --format=tar HEAD | tar -x -C "$$tmpdir" && \
	$(MAKE) -C "$$tmpdir" run

clean:
	rm -rf .pytest_cache .hypothesis results.csv
	find . -type d -name __pycache__ -exec rm -rf {} +
