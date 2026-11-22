# Python and dependencies are pinned; the project is installed into /app/.venv.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=300 \
    PATH="/app/.venv/bin:${PATH}"

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.10.7

WORKDIR /app

# dependency layer: changes only when pyproject.toml or uv.lock change
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

COPY configs ./configs
COPY src ./src
RUN uv sync --frozen

# tests are needed only by the test service; copied after the install layer
COPY tests ./tests

RUN useradd --create-home --uid 1000 app \
 && mkdir -p /app/outputs /app/report /app/outputs_smoke /app/report_smoke /app/outputs_demo /app/report_demo \
 && chown -R app:app /app
USER app

EXPOSE 8000

CMD ["python", "-m", "elevrl.cli", "smoke", "--config", "configs/smoke.yaml"]
