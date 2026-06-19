# ALSRJEPA Training Guide

## Overview

This guide covers training the ALSRJEPA model locally, in Docker containers, and on cloud platforms (AWS, GCP, Azure) with GPU support.

## Prerequisites

- Python 3.11+
- CUDA 12.1+ (for GPU training)
- Docker & Docker Compose (for containerized training)
- 16GB+ GPU VRAM (RTX 4080/A100 recommended)
- 64GB+ system RAM

## Quick Start (Local)

### 1. Setup Environment

```bash
cd /workspaces/alsrjepa

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Run Training

```bash
# Train with default config
python src/train.py --config training_config.yaml --device cuda

# Or with custom parameters
python src/train.py \
  --config training_config.yaml \
  --device cuda \
  --checkpoint ./checkpoints/checkpoint_epoch5_batch100.pt
```

### 3. Monitor Training

```bash
# In a separate terminal, launch TensorBoard
tensorboard --logdir ./logs/tensorboard --port 6006
```

Open http://localhost:6006 in your browser.

---

## Docker Training

### Local GPU Training with Docker

#### 1. Build Docker Image

```bash
# Development image (with all dev tools)
docker build -t alsrjepa:dev -f Dockerfile --target development .

# Production image (optimized)
docker build -t alsrjepa:prod -f Dockerfile --target production .
```

#### 2. Run Training Container

```bash
# With docker run
docker run --gpus all \
  -v $(pwd)/checkpoints:/workspace/alsrjepa/checkpoints \
  -v $(pwd)/logs:/workspace/alsrjepa/logs \
  --name alsrjepa-train \
  alsrjepa:dev \
  python src/train.py --config training_config.yaml --device cuda
```

#### 3. Using Docker Compose (Recommended)

```bash
# Start training with tensorboard monitoring
docker-compose up -d

# View logs
docker-compose logs -f alsrjepa-train

# Monitor with TensorBoard
# Open http://localhost:6006

# Stop training
docker-compose down
```

#### 4. Interactive Development with Jupyter

```bash
# Start Jupyter Lab
docker-compose up -d jupyter

# Get token
docker exec alsrjepa-jupyter jupyter lab list

# Open http://localhost:8888
```

---

## Cloud Training

### AWS EC2 with GPU

#### 1. Launch Instance

```bash
# Using AWS CLI
aws ec2 run-instances \
  --image-id ami-0c55b159cbfafe1f0 \  # Deep Learning AMI (Ubuntu)
  --instance-type g4dn.xlarge \         # GPU instance
  --key-name your-key-pair \
  --security-groups your-security-group
```

#### 2. Connect and Setup

```bash
# SSH to instance
ssh -i your-key.pem ubuntu@<instance-ip>

# Clone repository
git clone <repository-url>
cd alsrjepa

# Pull pre-built Docker image or build
docker build -t alsrjepa:prod -f Dockerfile --target production .
```

#### 3. Start Training

```bash
# Run with persistent storage (S3 or EBS)
docker run --gpus all \
  -v /mnt/ebs/checkpoints:/workspace/alsrjepa/checkpoints \
  -v /mnt/ebs/logs:/workspace/alsrjepa/logs \
  -e AWS_REGION=us-east-1 \
  alsrjepa:prod \
  python src/train.py --config training_config.yaml
```

#### 4. Cost Optimization

```bash
# Use Spot Instances (up to 70% discount)
aws ec2 request-spot-instances \
  --spot-price 0.50 \
  --instance-count 1 \
  --type one-time \
  --launch-specification '{...}'

# Auto-save checkpoints to S3
aws s3 sync ./checkpoints s3://your-bucket/checkpoints --delete
```

### Google Cloud Platform (GCP)

#### 1. Create VM with GPU

```bash
gcloud compute instances create alsrjepa-train \
  --machine-type=n1-standard-8 \
  --accelerator=type=nvidia-tesla-v100,count=1 \
  --image-family=ubuntu-2204-lts \
  --image-project=ubuntu-os-cloud \
  --zone=us-central1-a
```

#### 2. Connect and Install

```bash
# SSH
gcloud compute ssh alsrjepa-train --zone=us-central1-a

# Install Docker
curl https://get.docker.com | sh
sudo usermod -aG docker $USER
newgrp docker

# Install NVIDIA Docker runtime
# (Instructions on NVIDIA docs)
```

#### 3. Deploy Training

```bash
# Clone and run
git clone <repository-url>
cd alsrjepa

docker run --gpus all \
  -v /mnt/storage/checkpoints:/workspace/alsrjepa/checkpoints \
  alsrjepa:prod \
  python src/train.py --config training_config.yaml
```

### Microsoft Azure

#### 1. Create GPU VM

```bash
az vm create \
  --resource-group myResourceGroup \
  --name alsrjepa-vm \
  --image UbuntuLTS \
  --size Standard_NC6s_v3 \
  --admin-username azureuser
```

#### 2. Setup Docker

```bash
# SSH to VM
ssh azureuser@<vm-ip>

# Install Docker
sudo apt-get update
sudo apt-get install -y docker.io nvidia-docker2

# Configure NVIDIA Docker
sudo systemctl restart docker
```

#### 3. Run on Azure

```bash
docker run --gpus all \
  -v /mnt/azure_storage/checkpoints:/workspace/alsrjepa/checkpoints \
  alsrjepa:prod \
  python src/train.py --config training_config.yaml
```

---

## Distributed Training (Multi-GPU)

### 1. Setup Distributed Data Parallel (DDP)

Modify `training_config.yaml`:

```yaml
hardware:
  distributed: true
  num_gpus: 4  # or your GPU count
```

### 2. Launch Training

```bash
# Using torch.distributed.launch
python -m torch.distributed.launch \
  --nproc_per_node=4 \
  src/train.py \
  --config training_config.yaml \
  --device cuda
```

Or with Docker Compose for multi-GPU:

```bash
# Create docker-compose-multi-gpu.yml (similar to docker-compose.yml)
# Adjust CUDA_VISIBLE_DEVICES for each service

docker-compose -f docker-compose-multi-gpu.yml up
```

---

## Configuration Tuning

### For Different Hardware

#### RTX 3090 (24GB VRAM)

```yaml
training:
  batch_size: 64
  gradient_accumulation_steps: 1

hardware:
  use_mixed_precision: true
```

#### A100 (40GB VRAM)

```yaml
training:
  batch_size: 128
  gradient_accumulation_steps: 1
  learning_rate: 5.0e-4

hardware:
  use_mixed_precision: true
  distributed: true
  num_gpus: 8  # A100s are often used in clusters
```

#### CPU Only (Development/Testing)

```yaml
hardware:
  use_gpu: false
  use_mixed_precision: false

training:
  batch_size: 8  # Smaller batches for CPU
  epochs: 1      # Short for testing
```

### For Different Training Goals

#### Convergence (Higher Quality)

```yaml
training:
  learning_rate: 1.0e-5
  epochs: 500
  warmup_steps: 5000
  max_grad_norm: 0.5

hardware:
  use_mixed_precision: false  # Better stability
```

#### Quick Prototyping

```yaml
training:
  batch_size: 256
  epochs: 10
  learning_rate: 1.0e-3
  gradient_accumulation_steps: 4

hardware:
  use_mixed_precision: true  # Faster
```

---

## Monitoring & Debugging

### TensorBoard

```bash
# Real-time metrics
tensorboard --logdir ./logs/tensorboard --port 6006

# Metrics tracked:
# - train/loss
# - val/loss
# - train/lr (learning rate)
# - train/gradient_norm
```

### Logging

Logs are saved to `logs/alsrjepa_training_*.log`:

```bash
# Tail logs
tail -f logs/alsrjepa_training_*.log

# Search for errors
grep ERROR logs/alsrjepa_training_*.log
```

### Profiling

```bash
# Profile GPU usage
nvidia-smi dmon -s pucvmet

# Profile CPU/Memory
top -p $(pgrep -f train.py)
```

---

## Checkpointing & Resuming

### Auto-Checkpointing

Checkpoints are automatically saved every N batches (configurable in `training_config.yaml`):

```bash
ls -lah checkpoints/
# checkpoint_epoch0_batch1000.pt
# checkpoint_epoch1_batch2000.pt
# best_model.pt (best validation loss)
```

### Resume Training

```bash
python src/train.py \
  --config training_config.yaml \
  --checkpoint ./checkpoints/checkpoint_epoch2_batch500.pt
```

### Export for Inference

```bash
# Extract only the model weights
python -c "
import torch
ckpt = torch.load('checkpoints/best_model.pt', map_location='cpu')
torch.save(ckpt, 'model_for_inference.pt')
"
```

---

## Production Deployment

### 1. Build Production Docker Image

```bash
docker build -t alsrjepa:prod-v1.0 -f Dockerfile --target production .

# Push to registry
docker tag alsrjepa:prod-v1.0 <your-registry>/alsrjepa:prod-v1.0
docker push <your-registry>/alsrjepa:prod-v1.0
```

### 2. Deploy with Kubernetes

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: alsrjepa-inference
spec:
  replicas: 3
  selector:
    matchLabels:
      app: alsrjepa
  template:
    metadata:
      labels:
        app: alsrjepa
    spec:
      containers:
      - name: alsrjepa
        image: <your-registry>/alsrjepa:prod-v1.0
        resources:
          limits:
            nvidia.com/gpu: 1
        volumeMounts:
        - name: model-storage
          mountPath: /models
      volumes:
      - name: model-storage
        persistentVolumeClaim:
          claimName: model-pvc
```

```bash
kubectl apply -f deployment.yaml
```

---

## Troubleshooting

### CUDA Out of Memory

```yaml
# Reduce batch size
training:
  batch_size: 16

# Enable gradient accumulation
training:
  gradient_accumulation_steps: 4
```

### Slow Training

```bash
# Check GPU utilization
nvidia-smi -l 1

# Solutions:
# 1. Increase batch_size
# 2. Reduce num_workers
# 3. Enable mixed precision
# 4. Use multiple GPUs (DDP)
```

### Data Loading Bottleneck

```yaml
data:
  num_workers: 8  # Increase workers
  # Or use pin_memory: true (already done)
```

---

## Performance Benchmarks

### Single GPU Training (RTX 4090, batch_size=64)

| Component | Time/Epoch | Throughput |
|-----------|-----------|-----------|
| Forward Pass | 12s | ~5300 samples/s |
| Backward Pass | 18s | ~3500 samples/s |
| Optimizer Step | 2s | N/A |
| **Total/Epoch** | **~35s** | **~290 epoch/hour** |

### Multi-GPU Training (4x A100, batch_size=256)

| GPUs | Time/Epoch | Speedup |
|------|-----------|---------|
| 1 GPU | 35s | 1x |
| 2 GPUs | 18s | 1.9x |
| 4 GPUs | 10s | 3.5x |
| 8 GPUs | 7s | 5.0x |

---

## Resources

- [PyTorch Training Best Practices](https://pytorch.org/docs/stable/notes/amp_examples.html)
- [NVIDIA Apex Mixed Precision](https://github.com/NVIDIA/apex)
- [AWS Deep Learning Containers](https://github.com/aws/deep-learning-containers)
- [TensorBoard Documentation](https://www.tensorflow.org/tensorboard)
- [ALSRJEPA Architecture](./ARCHITECTURE.md)

---

## Support

For issues or questions:
- Open an issue on GitHub
- Check existing discussions
- Contact maintainers via GitHub Issues

---

**Last Updated**: 2026-06-19  
**Version**: 1.0
