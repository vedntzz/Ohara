FROM python:3.11-slim

WORKDIR /app

# System deps for PyMuPDF + tree-sitter
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirement.txt .
RUN pip install --no-cache-dir -r requirement.txt

# Pre-download ML models so startup is instant
COPY scripts/download_models.py scripts/
RUN python scripts/download_models.py

# Copy source
COPY src/ src/
COPY sample_docs/ sample_docs/
COPY eval_data/ eval_data/
COPY scripts/ scripts/

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
