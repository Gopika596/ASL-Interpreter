FROM python:3.11-slim AS builder

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM python:3.11-slim AS runtime

WORKDIR /app

# Install FFmpeg for pyttsx3 audio synthesis
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

COPY . .

# Ensure model directories exist
RUN mkdir -p /app/data /app/ml_pipeline/models /app/ml_pipeline/datasets/raw

EXPOSE 5000
CMD ["gunicorn", "--worker-class", "gevent", "--workers", "1", "--threads", "1", "--bind", "0.0.0.0:5000", "--timeout", "120", "--graceful-timeout", "30", "app.main:app"]
