#!/bin/bash
# Launch ALSRJEPA training on Google Cloud Platform
# Usage: ./scripts/gcp_launch_training.sh <project-id> <zone>

set -e

PROJECT_ID=${1:-your-project-id}
ZONE=${2:-us-central1-a}
MACHINE_TYPE=${3:-n1-standard-8}
GPU_TYPE=${4:-nvidia-tesla-v100}
GPU_COUNT=${5:-1}

INSTANCE_NAME="alsrjepa-training-$(date +%s)"

echo "Launching GCP VM for ALSRJEPA training..."
echo "  Project: ${PROJECT_ID}"
echo "  Zone: ${ZONE}"
echo "  Machine Type: ${MACHINE_TYPE}"
echo "  GPU: ${GPU_COUNT}x ${GPU_TYPE}"

# Create VM instance
gcloud compute instances create "${INSTANCE_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type="${MACHINE_TYPE}" \
  --accelerator=type="${GPU_TYPE}",count="${GPU_COUNT}" \
  --image-family=ubuntu-2204-lts \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=50GB \
  --boot-disk-type=pd-ssd \
  --metadata=enable-oslogin=TRUE

echo "✓ GCP instance created: ${INSTANCE_NAME}"

# Wait for instance to be running
echo "Waiting for instance to be ready..."
sleep 20

# Get instance IP
EXTERNAL_IP=$(gcloud compute instances describe "${INSTANCE_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --format='get(networkInterfaces[0].accessConfigs[0].natIP)')

echo "✓ Instance running!"
echo "  External IP: ${EXTERNAL_IP}"
echo ""

# SSH into instance and setup
echo "Setting up Docker and NVIDIA runtime..."
gcloud compute ssh "${INSTANCE_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --command='
    # Update packages
    sudo apt-get update
    sudo apt-get install -y curl git
    
    # Install Docker
    curl https://get.docker.com | sh
    sudo usermod -aG docker $USER
    newgrp docker
    
    # Install NVIDIA CUDA
    sudo apt-get install -y \
      linux-headers-$(uname -r) \
      nvidia-cuda-toolkit
    
    # Install NVIDIA Docker runtime
    distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
    curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
    curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
      sudo tee /etc/apt/sources.list.d/nvidia-docker.list
    
    sudo apt-get update
    sudo apt-get install -y nvidia-docker2
    sudo systemctl restart docker
    
    # Create storage directories
    mkdir -p ~/checkpoints ~/logs ~/data
    
    # Optional: Mount GCS bucket
    # curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo apt-key add -
    # echo "deb https://packages.cloud.google.com/apt gcsfuse-bionic main" | sudo tee /etc/apt/sources.list.d/gcsfuse.list
    # sudo apt-get update && sudo apt-get install -y gcsfuse
    # gcsfuse your-bucket ~/gcs-storage
    
    echo "✓ Setup complete"
  '

# Copy training config
echo "Uploading training configuration..."
gcloud compute scp training_config.yaml "${INSTANCE_NAME}":~/ \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}"

echo ""
echo "✓ GCP instance is ready for training!"
echo ""
echo "To connect and run training:"
echo "  gcloud compute ssh ${INSTANCE_NAME} --project=${PROJECT_ID} --zone=${ZONE}"
echo ""
echo "To pull and run the training container:"
echo "  docker run --gpus all \\"
echo "    -v ~/checkpoints:/workspace/alsrjepa/checkpoints \\"
echo "    -v ~/logs:/workspace/alsrjepa/logs \\"
echo "    <registry>/alsrjepa:prod \\"
echo "    python src/train.py --config training_config.yaml"
echo ""
echo "To terminate instance when done:"
echo "  gcloud compute instances delete ${INSTANCE_NAME} --project=${PROJECT_ID} --zone=${ZONE}"
