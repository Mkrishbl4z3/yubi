FROM python:3.12.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --no-deps -r /app/requirements.lock

COPY pyproject.toml README.md SUBMISSION.md /app/
COPY src /app/src
COPY tests /app/tests
COPY data /app/data
COPY benchmarks /app/benchmarks

CMD ["sh", "-c", "python -m bondengine price --bonds data/bonds.csv --curve data/curve.yaml && pytest && python -m bondengine benchmark --out benchmarks/results.md"]
