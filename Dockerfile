FROM python:3.13-slim

# LightGBM a besoin d'OpenMP.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /srv
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --extra app
COPY app ./app
COPY assets ./assets
COPY .streamlit ./.streamlit

RUN useradd --create-home nova
USER nova
ENV PATH="/srv/.venv/bin:$PATH"
EXPOSE 8501
CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.headless=true"]
