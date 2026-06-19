#!/bin/bash
# Launch ALSRJEPA training on AWS EC2
# Usage: ./scripts/aws_launch_training.sh <instance-type> <region>

set -e

INSTANCE_TYPE=${1:-g4dn.xlarge}
REGION=${2:-us-east-1}
AMI_ID=${3:-ami-0c55b159cbfafe1f0}  # Deep Learning AMI Ubuntu

INSTANCE_NAME="alsrjepa-training-$(date +%s)"
KEY_NAME="your-key-pair"
SECURITY_GROUP="your-security-group"
SUBNET_ID=""  # Leave empty for default VPC

echo "Launching AWS EC2 instance for ALSRJEPA training..."
echo "  Instance Type: ${INSTANCE_TYPE}"
echo "  Region: ${REGION}"
echo "  AMI: ${AMI_ID}"

# Create EC2 instance
INSTANCE_ID=$(aws ec2 run-instances \
  --image-id "${AMI_ID}" \
  --instance-type "${INSTANCE_TYPE}" \
  --key-name "${KEY_NAME}" \
  --security-groups "${SECURITY_GROUP}" \
  ${SUBNET_ID:+--subnet-id "${SUBNET_ID}"} \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=${INSTANCE_NAME}}]" \
  --region "${REGION}" \
  --query 'Instances[0].InstanceId' \
  --output text)

echo "✓ Instance launched: ${INSTANCE_ID}"

# Wait for instance to be running
echo "Waiting for instance to be running..."
aws ec2 wait instance-running \
  --instance-ids "${INSTANCE_ID}" \
  --region "${REGION}"

# Get instance details
INSTANCE_INFO=$(aws ec2 describe-instances \
  --instance-ids "${INSTANCE_ID}" \
  --region "${REGION}" \
  --query 'Reservations[0].Instances[0]' \
  --output json)

PUBLIC_IP=$(echo "${INSTANCE_INFO}" | jq -r '.PublicIpAddress')
PRIVATE_IP=$(echo "${INSTANCE_INFO}" | jq -r '.PrivateIpAddress')

echo "✓ Instance running!"
echo "  Public IP: ${PUBLIC_IP}"
echo "  Private IP: ${PRIVATE_IP}"
echo ""
echo "Waiting 30s for SSH to be available..."
sleep 30

# Copy training files to instance
echo "Uploading training configuration..."
scp -i ~/.ssh/${KEY_NAME}.pem \
  -o StrictHostKeyChecking=no \
  training_config.yaml \
  ubuntu@${PUBLIC_IP}:~/

# SSH and setup
echo "Setting up training environment on instance..."
ssh -i ~/.ssh/${KEY_NAME}.pem \
  -o StrictHostKeyChecking=no \
  ubuntu@${PUBLIC_IP} << 'EOF'

# Install Docker
curl https://get.docker.com | sh
sudo usermod -aG docker ubuntu

# Install NVIDIA Docker
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update && sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker

# Create directories
mkdir -p ~/checkpoints ~/logs ~/data

# Create mount for larger storage if needed
# (Typically attached via AWS console)

echo "✓ Environment setup complete"

EOF

echo ""
echo "✓ AWS instance is ready for training!"
echo ""
echo "To connect and run training:"
echo "  ssh -i ~/.ssh/${KEY_NAME}.pem ubuntu@${PUBLIC_IP}"
echo ""
echo "To pull and run the training container:"
echo "  docker run --gpus all \\"
echo "    -v ~/checkpoints:/workspace/alsrjepa/checkpoints \\"
echo "    -v ~/logs:/workspace/alsrjepa/logs \\"
echo "    <registry>/alsrjepa:prod \\"
echo "    python src/train.py --config training_config.yaml"
echo ""
echo "To terminate instance when done:"
echo "  aws ec2 terminate-instances --instance-ids ${INSTANCE_ID} --region ${REGION}"
