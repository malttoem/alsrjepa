#!/bin/bash
# AWS Free Tier Training Setup
# Creates EC2 instance with GPU or CPU for ALSRJEPA training
# Free Tier: t3.micro (1yr), t3.small (1yr), or GPU instances (limited)

set -e

INSTANCE_TYPE="${1:-t3.small}"  # Free tier: t3.micro, t3.small
REGION="${2:-us-east-1}"        # Free tier region
KEY_NAME="${3:-alsrjepa-key}"   # EC2 key pair name

echo "🚀 AWS EC2 Free Tier Setup for ALSRJEPA"
echo "Instance Type: $INSTANCE_TYPE"
echo "Region: $REGION"
echo ""

# Step 1: Check AWS CLI
if ! command -v aws &> /dev/null; then
    echo "❌ AWS CLI not found. Install: https://aws.amazon.com/cli/"
    exit 1
fi

# Step 2: Create or check key pair
echo "📝 Checking EC2 Key Pair..."
if ! aws ec2 describe-key-pairs --key-names $KEY_NAME --region $REGION 2>/dev/null; then
    echo "Creating key pair: $KEY_NAME"
    aws ec2 create-key-pair \
        --key-name $KEY_NAME \
        --region $REGION \
        --query 'KeyMaterial' \
        --output text > ${KEY_NAME}.pem
    chmod 400 ${KEY_NAME}.pem
    echo "✅ Key pair created: ${KEY_NAME}.pem"
else
    echo "✅ Key pair already exists"
fi

# Step 3: Create security group
echo "🔒 Creating security group..."
SG_NAME="alsrjepa-sg"
if aws ec2 describe-security-groups --group-names $SG_NAME --region $REGION 2>/dev/null; then
    SG_ID=$(aws ec2 describe-security-groups --group-names $SG_NAME --region $REGION --query 'SecurityGroups[0].GroupId' --output text)
    echo "✅ Security group exists: $SG_ID"
else
    SG_ID=$(aws ec2 create-security-group \
        --group-name $SG_NAME \
        --description "ALSRJEPA training security group" \
        --region $REGION \
        --query 'GroupId' \
        --output text)
    
    # Allow SSH
    aws ec2 authorize-security-group-ingress \
        --group-id $SG_ID \
        --protocol tcp \
        --port 22 \
        --cidr 0.0.0.0/0 \
        --region $REGION
    
    # Allow TensorBoard
    aws ec2 authorize-security-group-ingress \
        --group-id $SG_ID \
        --protocol tcp \
        --port 6006 \
        --cidr 0.0.0.0/0 \
        --region $REGION
    
    echo "✅ Security group created: $SG_ID"
fi

# Step 4: Launch instance
echo "🚀 Launching EC2 instance..."

# Ubuntu 22.04 LTS AMI (free tier eligible)
# Find latest: aws ec2 describe-images --owners 099720109477 --region $REGION --query 'sort_by(Images[?Name==`ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*`], &CreationDate)[-1].ImageId' --output text

UBUNTU_AMI="ami-0c02fb670928d3c3b"  # Ubuntu 22.04 in us-east-1 (update for other regions)

INSTANCE_ID=$(aws ec2 run-instances \
    --image-id $UBUNTU_AMI \
    --instance-type $INSTANCE_TYPE \
    --key-name $KEY_NAME \
    --security-group-ids $SG_ID \
    --region $REGION \
    --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=alsrjepa-training}]' \
    --user-data file://- \
    --query 'Instances[0].InstanceId' \
    --output text << 'USERDATA'
#!/bin/bash
set -e
echo "Starting user data script..."

# Update system
apt-get update
apt-get upgrade -y

# Install dependencies
apt-get install -y \
    python3.11 \
    python3-pip \
    git \
    build-essential \
    libssl-dev \
    libffi-dev \
    curl

# Install PyTorch (CPU for t3 instances, GPU if available)
pip3 install --no-cache-dir \
    torch \
    torchvision \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cpu

# Clone and setup ALSRJEPA
cd /home/ubuntu
git clone https://github.com/malttoem/alsrjepa.git
cd alsrjepa
pip3 install -q -e .
pip3 install -q tensorboard pyyaml

# Create training directories
mkdir -p checkpoints logs

# Create startup script
cat > /home/ubuntu/start_training.sh << 'EOF'
#!/bin/bash
cd /home/ubuntu/alsrjepa
python3 src/train.py --config training_config.yaml --device cpu
EOF

chmod +x /home/ubuntu/start_training.sh

echo "✅ ALSRJEPA setup complete on $(date)" > /home/ubuntu/setup_complete.log
chown -R ubuntu:ubuntu /home/ubuntu/alsrjepa
USERDATA

    echo "✅ Instance launching: $INSTANCE_ID"
)

# Step 5: Wait for instance
echo "⏳ Waiting for instance to be running..."
aws ec2 wait instance-running --instance-ids $INSTANCE_ID --region $REGION

# Get public IP
PUBLIC_IP=$(aws ec2 describe-instances \
    --instance-ids $INSTANCE_ID \
    --region $REGION \
    --query 'Reservations[0].Instances[0].PublicIpAddress' \
    --output text)

echo ""
echo "✅ Instance ready!"
echo ""
echo "═══════════════════════════════════════════════════════════"
echo "Instance Details:"
echo "  ID: $INSTANCE_ID"
echo "  IP: $PUBLIC_IP"
echo "  Region: $REGION"
echo "  Type: $INSTANCE_TYPE"
echo "═══════════════════════════════════════════════════════════"
echo ""
echo "SSH Connection:"
echo "  ssh -i ${KEY_NAME}.pem ubuntu@${PUBLIC_IP}"
echo ""
echo "Start training:"
echo "  ssh -i ${KEY_NAME}.pem ubuntu@${PUBLIC_IP}"
echo "  cd alsrjepa"
echo "  python3 src/train.py --config training_config.yaml --device cpu"
echo ""
echo "Monitor TensorBoard:"
echo "  ssh -i ${KEY_NAME}.pem -L 6006:localhost:6006 ubuntu@${PUBLIC_IP}"
echo "  # Then open: http://localhost:6006"
echo ""
echo "Terminate when done (to avoid charges):"
echo "  aws ec2 terminate-instances --instance-ids $INSTANCE_ID --region $REGION"
echo ""
echo "Notes:"
echo "  - t3.small is FREE for 12 months (first-time AWS users)"
echo "  - CPU training is slower but completely free"
echo "  - For GPU, use g4dn.xlarge (paid, ~$0.526/hr)"
echo "═══════════════════════════════════════════════════════════"
