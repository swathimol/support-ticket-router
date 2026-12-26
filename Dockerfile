FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir . && python -m ticketrouter.train && useradd -m app
USER app
EXPOSE 8000
CMD ["uvicorn","ticketrouter.api:app","--host","0.0.0.0","--port","8000"]
