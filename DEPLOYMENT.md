# Deployment Guide

This guide covers deploying ALSRJEPA in various environments: local, Docker, cloud, and edge devices.

## Table of Contents

1. [Local Deployment](#local-deployment)
2. [Docker](#docker)
3. [Cloud Platforms](#cloud-platforms)
4. [Edge Devices](#edge-devices)
5. [Performance Tuning](#performance-tuning)
6. [Monitoring](#monitoring)

---

## Local Deployment

### Single Machine

**Requirements:**
- Python 3.10+
- 2GB RAM minimum (8GB+ recommended)
- 5GB disk space

**Steps:**

```bash
# Clone and setup
git clone https://github.com/malttoem/alsrjepa.git
cd alsrjepa
python -m venv venv
source venv/bin/activate

# Install
pip install -r requirements.txt

# Test
pytest tests/ -q

# Run inference server (optional)
python scripts/inference_server.py --host 0.0.0.0 --port 8000
```

### Multi-GPU Setup

```bash
# Set CUDA devices
export CUDA_VISIBLE_DEVICES=0,1,2

# Run with data parallelism
python -c "
from src.integrated_model import IntegratedALSRJEPA
import torch

model = IntegratedALSRJEPA().to('cuda')
if torch.cuda.device_count() > 1:
    model = torch.nn.DataParallel(model)
print(f'Using {torch.cuda.device_count()} GPUs')
"
```

---

## Docker

### Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Expose port for inference server
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import torch; from src.integrated_model import IntegratedALSRJEPA" || exit 1

# Run inference server by default
CMD ["python", "scripts/inference_server.py", "--host", "0.0.0.0", "--port", "8000"]
```

### Docker Compose

```yaml
version: '3.8'

services:
  alsrjepa:
    build: .
    ports:
      - "8000:8000"
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - ALSRJEPA_LATENT_DIM=512
    volumes:
      - ./data:/app/data
      - ./checkpoints:/app/checkpoints
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  # Optional: Monitoring with Prometheus
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml
```

### Build and Run

```bash
# Build image
docker build -t alsrjepa:latest .

# Run container
docker run -it --gpus all \
  -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  alsrjepa:latest

# With Docker Compose
docker-compose up -d
```

---

## Cloud Platforms

### AWS SageMaker

```python
import sagemaker
from sagemaker.pytorch import PyTorch

# Create estimator
estimator = PyTorch(
    entry_point='scripts/train.py',
    role=sagemaker.get_execution_role(),
    instance_type='ml.p3.2xlarge',
    instance_count=1,
    framework_version='2.0.1',
    py_version='py310'
)

# Train
estimator.fit({'training': 's3://bucket/data'})

# Deploy
predictor = estimator.deploy(
    initial_instance_count=1,
    instance_type='ml.p3.2xlarge'
)
```

### Google Cloud Run

```dockerfile
# Dockerfile for Cloud Run
FROM python:3.11

WORKDIR /app
COPY . .
RUN pip install -r requirements.txt

CMD exec uvicorn scripts.inference_server:app --host 0.0.0.0 --port ${PORT:-8080}
```

Deploy:
```bash
gcloud run deploy alsrjepa \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

### Azure Container Instances

```bash
az container create \
  --resource-group myResourceGroup \
  --name alsrjepa \
  --image malttoem/alsrjepa:latest \
  --cpu 4 --memory 8 \
  --port 8000 \
  --environment-variables CUDA_VISIBLE_DEVICES=0
```

### HuggingFace Spaces

1. Create a new Space
2. Select Docker runtime
3. Upload repository files
4. Push to HF Hub:

```bash
git clone https://huggingface.co/spaces/your-user/your-space
cd your-space
cp -r ../alsrjepa/* .
git add .
git commit -m "Deploy ALSRJEPA"
git push
```

---

## Edge Devices

### Raspberry Pi

```bash
# Install lightweight dependencies
pip install -r requirements-edge.txt

# Reduce model size
python scripts/quantize_model.py \
  --model checkpoints/model.pt \
  --quantization int8 \
  --output checkpoints/model_quantized.pt

# Run inference with reduced config
python -c "
from src.integrated_model import IntegratedALSRJEPA

config = {
    'latent_dim': 128,        # Reduced
    'action_dim': 8,          # Reduced
    'memory_size': 100,       # Small
    'mcts_simulations': 10    # Few
}
model = IntegratedALSRJEPA(config)
print('Running on Raspberry Pi')
"
```

### NVIDIA Jetson

```bash
# For Jetson with CUDA
docker run -it --runtime nvidia \
  -v /path/to/data:/data \
  nvcr.io/nvidia/pytorch:22.12-py3

# Then install ALSRJEPA
git clone https://github.com/malttoem/alsrjepa.git
cd alsrjepa
pip install -r requirements.txt
```

### Intel Movidius / NPU

Use OpenVINO toolkit:

```bash
# Convert model to OpenVINO format
python -m openvino.tools.mo \
  --framework pytorch \
  --input_model checkpoints/model.pt \
  --output_dir ./openvino_model

# Run inference
from openvino.inference_engine import IECore

ie = IECore()
net = ie.read_network(model='openvino_model/model.xml')
exec_net = ie.load_network(net, 'MYRIAD')
```

---

## Performance Tuning

### Memory Optimization

```python
# Reduce memory footprint
config = {
    'latent_dim': 256,        # Smaller latent space
    'memory_size': 500,       # Fewer memory slots
    'mcts_simulations': 50,   # Fewer MCTS iterations
}

model = IntegratedALSRJEPA(config)

# Use gradient checkpointing (if training)
model.use_gradient_checkpointing = True
```

### Speed Optimization

```bash
# Enable cuDNN auto-tuner (faster convolutions)
export CUDNN_BENCHMARK=1

# Use mixed precision (FP16)
python -c "
import torch
from torch.cuda.amp import autocast

with autocast():
    results = model(input_data)
"

# Profile performance
python scripts/benchmark.py --model checkpoints/model.pt --iterations 100
```

### Batch Processing

```python
# Process multiple inputs efficiently
batch_size = 32
input_batch = torch.randn(batch_size, 768)

results = model(input_batch, modality='text')
# Results include batched outputs
```

---

## Monitoring

### Prometheus Metrics

```python
# In inference_server.py
from prometheus_client import Counter, Histogram, start_http_server
import time

inference_count = Counter('alsrjepa_inference_total', 'Total inferences')
inference_time = Histogram('alsrjepa_inference_seconds', 'Inference time')

@inference_time.time()
def predict(input_data):
    results = model(input_data)
    inference_count.inc()
    return results

# Start metrics server
start_http_server(8001)
```

### Logging

```python
import logging
from pythonjsonlogger import jsonlogger

logger = logging.getLogger()
handler = logging.StreamHandler()
formatter = jsonlogger.JsonFormatter()
handler.setFormatter(formatter)
logger.addHandler(handler)

logger.info('Model loaded', extra={'model_size': '2GB', 'latent_dim': 512})
```

### Health Checks

```bash
# Kubernetes-style health check
curl http://localhost:8000/health

# Response:
# {
#   "status": "healthy",
#   "model_loaded": true,
#   "gpu_available": true,
#   "uptime_seconds": 3600
# }
```

---

## Troubleshooting Deployment

### GPU Not Detected

```bash
# Check CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Check drivers
nvidia-smi

# Force CPU if needed
export CUDA_VISIBLE_DEVICES=''
```

### Out of Memory

```bash
# Reduce model size
config = {'latent_dim': 128, 'memory_size': 100}

# Enable memory monitoring
nvidia-smi dmon
```

### Slow Inference

```bash
# Profile to find bottleneck
python scripts/benchmark.py --profile

# Check disk I/O (for data loading)
iostat -x 1 10
```

---

## Security Checklist

- [ ] Use environment variables for secrets (API keys, passwords)
- [ ] Enable HTTPS for remote endpoints
- [ ] Set resource limits (CPU, memory)
- [ ] Use read-only filesystems where possible
- [ ] Run with non-root user in containers
- [ ] Scan dependencies: `safety check`
- [ ] Sign Docker images
- [ ] Enable audit logging

---

## Next Steps

- See [GETTING_STARTED.md](GETTING_STARTED.md) for development setup
- See [API.md](API.md) for API reference
- See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines

For deployment questions, open an issue or discussion on GitHub.
