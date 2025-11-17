# Dockerfile (Option A - use uvicorn)
FROM tensorflow/tensorflow:2.19.0

WORKDIR /app

# Copy app and model
COPY app ./app
COPY skin_cancer_model.h5 .

# Copy requirements first
COPY requirements.txt .

# Install dependencies as root (so binaries go into system PATH)
RUN python -m pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Create non-root user for runtime (optional)
RUN useradd -m appuser || true
USER appuser

EXPOSE 8000

# Run uvicorn directly (avoids gunicorn PATH issues)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
