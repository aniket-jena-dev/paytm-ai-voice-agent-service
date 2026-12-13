FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy LOGURU_LEVEL=INFO PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY bot.py outbox.py recordings.py service.py settings.py speech.py ./
USER 65532:65532
RUN .venv/bin/python -c "import service"
EXPOSE 8080
CMD ["sh", "-c", "exec .venv/bin/uvicorn service:create_app --factory --host 0.0.0.0 --port \"${PORT:-8080}\""]
