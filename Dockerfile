FROM python:3.12-slim

# uv installs the exact versions from uv.lock. Keep this tag in step with the uv
# version used to write the lockfile.
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so this layer stays cached when only the code changes.
# The cache mount keeps uv's download cache out of the image; without it, every
# package would be stored twice (cached and installed).
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Project code. .dockerignore keeps .env, virtualenvs, the index and logs out.
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"

RUN mkdir -p logs chroma_db docs/sample_documents

EXPOSE 8000 8001

CMD ["python", "run_mcp_server.py"]
