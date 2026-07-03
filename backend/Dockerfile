# Stage 1: Build base environment
FROM python:3.12-slim

WORKDIR /app

# Set environment paths and behaviors
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8000
ENV HOST=0.0.0.0
ENV MODEL_DIR=/app/results
ENV DATA_DIR=/app/data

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

EXPOSE 8000

# Healthcheck to verify FastAPI is active
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Start FastAPI server
CMD python3 -m uvicorn backend.main:app --host $HOST --port $PORT
