# Multi-stage build for ALSRJEPA training environment
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-dev \
    python3-pip \
    git \
    curl \
    build-essential \
    libssl-dev \
    libffi-dev \
    wget \
    vim \
    && rm -rf /var/lib/apt/lists/*

# Set Python3.11 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# Upgrade pip and install build tools
RUN python -m pip install --upgrade pip setuptools wheel

# Development stage
FROM base as development

WORKDIR /workspace/alsrjepa

# Copy requirements
COPY requirements.txt requirements-dev.txt requirements-optional.txt ./

# Install Python dependencies with pip cache
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -r requirements-dev.txt && \
    pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 && \
    pip install --no-cache-dir -r requirements-optional.txt || true

# Copy source code
COPY . .

# Install package in editable mode
RUN pip install -e .

# Expose tensorboard port
EXPOSE 6006

# Default command
CMD ["python", "src/training.py"]

# Production stage
FROM base as production

WORKDIR /workspace/alsrjepa

# Copy only requirements
COPY requirements.txt requirements-optional.txt ./

# Install only production dependencies
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Copy only source code (no dev files)
COPY src src
COPY latent_space latent_space
COPY orchestrator orchestrator
COPY agents agents
COPY memory memory
COPY modalities modalities
COPY world_models world_models
COPY neuro_symbolic neuro_symbolic
COPY knowledge_graph knowledge_graph
COPY htm_module htm_module
COPY memory_augmented memory_augmented
COPY diffusion_latent diffusion_latent
COPY mcts_planning mcts_planning
COPY liquid_networks liquid_networks
COPY causal_inference causal_inference
COPY energy_models energy_models
COPY pyproject.toml setup.py ./

# Install package
RUN pip install -e . 2>/dev/null || pip install .

# Expose tensorboard port
EXPOSE 6006

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import torch; print('GPU available:', torch.cuda.is_available())"

# Production command
ENTRYPOINT ["python", "-u", "src/training.py"]
CMD ["--config", "training_config.yaml"]
