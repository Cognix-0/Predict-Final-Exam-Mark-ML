FROM python:3.12-slim

WORKDIR /app

# Hugging Face Spaces expects the container to run on port 7860 by default
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=7860
ENV HOST=0.0.0.0
ENV MODEL_DIR=/app/results
ENV DATA_DIR=/app/data
ENV CORS_ORIGINS=*

# Install basic diagnostic tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source directories and parameters files
COPY backend/ ./backend
COPY ml/ ./ml
COPY results/ ./results
COPY data/ ./data

EXPOSE 7860

# Start FastAPI server on Hugging Face default port
CMD python3 -m uvicorn backend.main:app --host $HOST --port $PORT
