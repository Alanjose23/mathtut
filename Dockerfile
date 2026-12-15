FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12.2 /uv /bin/uv

WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1
# Dependencies first, so code changes don't reinstall them
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY app ./app
RUN uv sync --frozen --no-dev

# Secrets (ANTHROPIC_API_KEY, DEMO_REVIEW_TOKEN, ...) come from the platform's secret store at run time.
# Behind a load balancer, set FORWARDED_ALLOW_IPS to its address ranges (never "*") so rate limits see real IPs.
# Run with /tmp on tmpfs (a Dockerfile can't mount it) so Tesseract's temporary image copy never reaches disk:
#   docker run --tmpfs /tmp:size=256m ...   On a cloud platform, mount an in-memory volume at /tmp instead.
RUN useradd --create-home --uid 10001 demo && mkdir data && chown demo data
USER demo
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
