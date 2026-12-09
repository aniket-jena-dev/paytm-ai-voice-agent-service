FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY bot.py service.py settings.py ./
EXPOSE 7860
CMD [".venv/bin/uvicorn", "service:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
