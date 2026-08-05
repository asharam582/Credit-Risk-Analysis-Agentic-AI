# Container for the FastAPI scoring service.
# The model artifact (artifacts/model.joblib) must exist — run `python -m src.train`
# and `python -m src.calibrate` before building, or bake them into the build.
FROM python:3.13-slim

WORKDIR /app

# system deps for lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY agent/ ./agent/
COPY dataset/ ./dataset/
COPY artifacts/ ./artifacts/

# The agent talks to Ollama on the host. From inside Docker, point it at the host:
#   docker run -e OLLAMA_URL=http://host.docker.internal:11434 -p 8000:8000 credit-risk
ENV OLLAMA_URL=http://host.docker.internal:11434

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
