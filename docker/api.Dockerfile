FROM python:3.11.18-slim-bookworm


RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    PORT=8080

WORKDIR /app


COPY constraints.txt ./
COPY requirements/preflight-s4.txt requirements/api.txt requirements/
RUN pip install --no-cache-dir -r requirements/api.txt -c constraints.txt

COPY project.yaml ./
COPY src/ src/
COPY data/06_models/package/ data/06_models/package/


RUN useradd --create-home app \
    && mkdir -p data/db \
    && chown app:app data/db
USER app

EXPOSE 8080


CMD ["sh", "-c", "exec uvicorn asi_project.api.app:app --host 0.0.0.0 --port $PORT"]
