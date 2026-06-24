FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv sync --extra serve --extra anthropic --no-dev

EXPOSE 8000
ENTRYPOINT ["uv", "run", "scache", "--host", "0.0.0.0", "--port", "8000"]
