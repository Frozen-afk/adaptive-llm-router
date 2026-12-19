FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Runtime files only. Training scripts, datasets and encoder weights are not
# needed for the offline demo, which uses the small baseline router artifact.
COPY router ./router
COPY models/router_baseline.json ./models/router_baseline.json
COPY config ./config

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

USER appuser

ENV PROVIDER=mock \
    ROUTER_BACKEND=baseline \
    AUTO_MODEL=auto \
    SMALL_MODEL=mock-small \
    STRONG_MODEL=mock-strong \
    DB_PATH=/app/data/router.db \
    PRICING_PATH=/app/config/prices.json \
    HOST=0.0.0.0 \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.getenv('PORT', '8000'), timeout=2)"

CMD ["sh", "-c", "exec uvicorn router.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
