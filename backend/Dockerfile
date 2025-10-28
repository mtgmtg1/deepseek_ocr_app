# Backend Dockerfile - FastAPI + DeepSeek-OCR (AMD ROCm)
FROM rocm/pytorch:rocm6.2.1_ubuntu22.04_py3.10_pytorch_release_2.3.0

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    HSA_OVERRIDE_GFX_VERSION=9.0.6

WORKDIR /app

# Install system dependencies for PDF processing
RUN apt-get update && apt-get install -y \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy backend code
COPY main.py .

EXPOSE 9000

# Use uvicorn with environment variable for port
CMD uvicorn main:app --host ${API_HOST:-0.0.0.0} --port ${API_PORT:-9000} --workers 1
