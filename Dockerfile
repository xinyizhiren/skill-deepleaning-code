# Standard Dockerfile for Deep Learning Projects
#
# Build:
#   docker build -t dl-project:latest .
#
# Run training:
#   docker run --gpus all -v $(pwd)/data:/app/data -v $(pwd)/runs:/app/runs dl-project:latest python train.py
#
# Interactive:
#   docker run --gpus all -it dl-project:latest bash

FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

LABEL maintainer="xinyizhiren"
LABEL description="Deep Learning project with DL Code Standards"

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy dependency files first (for better caching)
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . /app/

# Add project root to PYTHONPATH
ENV PYTHONPATH="/app:${PYTHONPATH}"

# Default command (override with python train.py or python inference.py)
CMD ["python", "train.py", "--config", "configs/default.yaml"]
