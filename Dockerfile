FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    MPLCONFIGDIR=/tmp/.matplotlib \
    YFINANCE_CACHE_DIR=/tmp/.yfinance \
    ANALYST_HOST=0.0.0.0 \
    ANALYST_PORT=8001

WORKDIR /app

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --home-dir /tmp --no-create-home --shell /usr/sbin/nologin appuser

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && chown -R appuser:appgroup /app

USER 10001:10001

EXPOSE 8001

CMD ["uvicorn", "--factory", "financial_analyst.api.app:create_app", "--host", "0.0.0.0", "--port", "8001"]
