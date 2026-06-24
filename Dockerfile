# Multi-purpose image: serves the API, and (with the model baked in) is deployable
# to HuggingFace Spaces using the Docker SDK — the same artifact locally and in the cloud.
FROM python:3.11-slim

# libgomp1 is required by LightGBM at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY conf/ ./conf/
# Bake the trained artifact in if present (built after `make train`). HF Spaces can
# alternatively pull it from the HF Hub at startup — see DECISIONS.md.
COPY models/ ./models/

ENV MODEL_PATH=/app/models/uplift_model.joblib
# HF Spaces expects the app on 7860; default to 8000 locally and override there.
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn src.serve:app --host 0.0.0.0 --port ${PORT}"]
