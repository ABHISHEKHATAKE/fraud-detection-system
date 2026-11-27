FROM python:3.11-slim

# libgomp is required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1

# Bake a trained model into the image so the container is self-contained (~2 min).
# To use your own data/model instead, mount ./artifacts over /app/artifacts.
RUN python -m fraud train

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -f http://localhost:8000/health || exit 1
# One worker on purpose: the in-memory FeatureStore is per-process (see README: Productionising)
CMD ["uvicorn", "fraud.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
