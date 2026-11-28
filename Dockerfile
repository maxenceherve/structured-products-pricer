# Web app image: docker build -t spricer-web . && docker run -p 8501:8501 spricer-web
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv
WORKDIR /srv
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY web ./web
COPY .streamlit ./.streamlit
COPY streamlit_app.py ./
RUN uv sync --locked --no-dev --extra web
ENV PORT=8501
EXPOSE 8501
CMD ["sh", "-c", "uv run --no-sync streamlit run streamlit_app.py --server.port ${PORT} --server.address 0.0.0.0"]
