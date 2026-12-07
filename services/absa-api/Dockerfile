FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

# Copie les wheels locaux s'ils existent (téléchargés via download_wheels.bat)
COPY wheels/ /tmp/wheels/
COPY requirements.txt .
COPY requirements-torch.txt .

# Installation 100% hors-ligne depuis les wheels locaux
RUN pip install --no-cache-dir --no-index --find-links /tmp/wheels/ \
      torch transformers fastapi uvicorn prometheus-client prometheus-fastapi-instrumentator \
    && rm -rf /tmp/wheels

COPY app/ ./app/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
