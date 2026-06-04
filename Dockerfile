# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# System deps for LightGBM and XGBoost native libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create dirs expected at runtime
RUN mkdir -p data/raw data/processed models

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
