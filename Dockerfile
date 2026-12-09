FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    ARGON_DB_PATH=/data/argon_col_purity.sqlite3 \
    ARGON_CONFIG_PATH=/app/config/defaults.json

WORKDIR /app

COPY config ./config
COPY src ./src
COPY tests ./tests
COPY docs ./docs
COPY README.md pyproject.toml requirements.txt ./

RUN mkdir -p /data

EXPOSE 8000

CMD ["python3", "-m", "argon_col_purity.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
