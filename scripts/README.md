# ALSRJEPA Training Scripts

Scripts to facilitate training setup and deployment across different platforms.

## Scripts

### `docker_build_push.sh`
Build and push Docker images to a container registry.

**Usage:**
```bash
./scripts/docker_build_push.sh <registry> <image_name> <tag>

# Example:
./scripts/docker_build_push.sh docker.io myusername/alsrjepa v1.0
```

**What it does:**
- Builds development image (with dev tools)
- Builds production image (optimized)
- Tags both images
- Pushes to specified registry (Docker Hub, ECR, GCR, etc.)

---

### `aws_launch_training.sh`
Launch EC2 instance with GPU for training on AWS.

**Prerequisites:**
- AWS CLI configured
- SSH key pair created in AWS
- Security group with SSH access

**Usage:**
```bash
./scripts/aws_launch_training.sh [instance-type] [region] [ami-id]

# Examples:
./scripts/aws_launch_training.sh g4dn.xlarge us-east-1
./scripts/aws_launch_training.sh g4dn.2xlarge us-west-2 ami-xxx
```

**Instance Types:**
- `g4dn.xlarge` - 1x T4 GPU (8GB) - $0.35/hr
- `g4dn.2xlarge` - 1x T4 GPU (16GB) - $0.45/hr
- `g4dn.12xlarge` - 4x T4 GPU (64GB) - $1.46/hr
- `p3.2xlarge` - 1x V100 GPU (16GB) - $3.06/hr
- `p3.8xlarge` - 4x V100 GPU (64GB) - $12.24/hr

**What it does:**
1. Creates EC2 instance with GPU
2. Installs Docker and NVIDIA Docker runtime
3. Uploads training configuration
4. Returns connection details
5. Ready for Docker training

---

### `gcp_launch_training.sh`
Launch GCP Compute Engine VM with GPU for training.

**Prerequisites:**
- Google Cloud SDK installed and authenticated
- Project with billing enabled

**Usage:**
```bash
./scripts/gcp_launch_training.sh [project-id] [zone] [machine-type] [gpu-type] [gpu-count]

# Examples:
./scripts/gcp_launch_training.sh my-project us-central1-a n1-standard-8 nvidia-tesla-v100 1
./scripts/gcp_launch_training.sh my-project europe-west4-a n1-standard-16 nvidia-tesla-a100 8
```

**GPU Types:**
- `nvidia-tesla-t4` - 16GB, cost-effective
- `nvidia-tesla-v100` - 32GB, high-performance
- `nvidia-tesla-p100` - 16GB, older but still powerful
- `nvidia-tesla-a100` - 40GB, top performance

**What it does:**
1. Creates GCP VM instance with GPU
2. Installs Docker and NVIDIA runtime
3. Configures CUDA
4. Uploads training configuration
5. Returns connection details
6. Optional: Mount GCS bucket for persistent storage

---

## Quick Start Examples

### Local Docker Training

```bash
# Build development image
docker build -t alsrjepa:dev -f Dockerfile --target development .

# Run training
docker run --gpus all \
  -v $(pwd)/checkpoints:/workspace/alsrjepa/checkpoints \
  -v $(pwd)/logs:/workspace/alsrjepa/logs \
  alsrjepa:dev \
  python src/train.py --config training_config.yaml
```

### Docker Compose (Local + TensorBoard)

```bash
docker-compose up -d
docker-compose logs -f alsrjepa-train
# TensorBoard: http://localhost:6006
docker-compose down
```

### AWS Deployment

```bash
# 1. Configure AWS CLI and SSH key
aws configure

# 2. Launch instance
./scripts/aws_launch_training.sh g4dn.xlarge us-east-1

# 3. Connect when ready
ssh -i ~/.ssh/your-key.pem ubuntu@<instance-ip>

# 4. Run training
docker run --gpus all \
  -v ~/checkpoints:/workspace/alsrjepa/checkpoints \
  <registry>/alsrjepa:prod \
  python src/train.py --config training_config.yaml

# 5. Monitor
nvidia-smi -l 1
tensorboard --logdir ~/logs

# 6. Cleanup
aws ec2 terminate-instances --instance-ids <instance-id>
```

### GCP Deployment

```bash
# 1. Authenticate
gcloud auth login

# 2. Launch instance
./scripts/gcp_launch_training.sh my-project us-central1-a n1-standard-8

# 3. Connect when ready
gcloud compute ssh alsrjepa-training-xxx --zone=us-central1-a

# 4. Run training
docker run --gpus all \
  -v ~/checkpoints:/workspace/alsrjepa/checkpoints \
  <registry>/alsrjepa:prod \
  python src/train.py --config training_config.yaml

# 5. Monitor
nvidia-smi -l 1

# 6. Cleanup
gcloud compute instances delete alsrjepa-training-xxx --zone=us-central1-a
```

---

## Environment Variables

See `.env.example` for all available configuration options:

```bash
# Copy and customize
cp .env.example .env
source .env

# Key variables
export CUDA_VISIBLE_DEVICES=0
export BATCH_SIZE=32
export LEARNING_RATE=0.0001
```

---

## Cost Estimation

### AWS G4DN (T4 GPU)
- `g4dn.xlarge`: ~$0.35/hr
- 100 epochs (10 hours): ~$3.50
- Monthly (24/7): ~$252

### GCP (V100)
- `n1-standard-8 + 1x V100`: ~$1.50/hr
- 100 epochs (10 hours): ~$15
- Monthly (24/7): ~$1,080

### Tips to Save:
1. Use Spot Instances (AWS) - 70% discount
2. Use Preemptible VMs (GCP) - 70% discount
3. Train during off-peak hours
4. Use smaller GPU types for prototyping
5. Scale down when not training

---

## Troubleshooting

### Docker Permission Denied

```bash
# Add user to docker group (AWS/GCP)
sudo usermod -aG docker $USER
newgrp docker
```

### GPU Not Detected

```bash
# Verify NVIDIA Docker runtime
docker run --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi

# If fails, reinstall NVIDIA Docker:
# https://github.com/NVIDIA/nvidia-docker
```

### Out of Memory

Reduce batch size in `training_config.yaml`:
```yaml
training:
  batch_size: 16  # or lower
```

### Slow Data Loading

Increase workers:
```yaml
data:
  num_workers: 8  # or more
```

---

## Support

For issues:
1. Check logs: `docker logs <container-id>`
2. Check scripts exit codes: `echo $?`
3. Verify GPU: `nvidia-smi`
4. Check Docker: `docker ps -a`

---

**Last Updated**: 2026-06-19
