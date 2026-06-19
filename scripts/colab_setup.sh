#!/bin/bash
# Quick setup script for Google Colab
# Run this in Colab: !bash scripts/colab_setup.sh

set -e

echo "🚀 ALSRJEPA Colab Setup Starting..."

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}[1/5] Mounting Google Drive...${NC}"
python3 << 'EOF'
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
print("✅ Google Drive mounted at /content/drive")
EOF

echo -e "${BLUE}[2/5] Cloning ALSRJEPA repository...${NC}"
cd /content
if [ ! -d "alsrjepa" ]; then
    git clone https://github.com/malttoem/alsrjepa.git
    echo "✅ Repository cloned"
else
    echo "✅ Repository already exists"
fi
cd alsrjepa

echo -e "${BLUE}[3/5] Installing dependencies...${NC}"
pip install -q -e .
pip install -q tensorboard pyyaml

echo -e "${BLUE}[4/5] Checking GPU...${NC}"
python3 << 'EOF'
import torch
if torch.cuda.is_available():
    print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("⚠️  GPU not available - check Runtime settings in Colab")
EOF

echo -e "${BLUE}[5/5] Creating checkpoint directories...${NC}"
mkdir -p /content/drive/MyDrive/alsrjepa_checkpoints
mkdir -p /content/drive/MyDrive/alsrjepa_logs

echo ""
echo -e "${GREEN}✅ Setup Complete!${NC}"
echo ""
echo "Next steps:"
echo "1. Create training config:"
echo "   cp training_config.yaml training_config_colab.yaml"
echo ""
echo "2. Edit training_config_colab.yaml:"
echo "   - Set checkpoint_dir to: /content/drive/MyDrive/alsrjepa_checkpoints"
echo "   - Set log_dir to: /content/drive/MyDrive/alsrjepa_logs"
echo "   - Increase batch_size and epochs for GPU"
echo ""
echo "3. Start training:"
echo "   python src/train.py --config training_config_colab.yaml --device cuda"
echo ""
echo "4. Monitor in another cell:"
echo "   %tensorboard --logdir /content/drive/MyDrive/alsrjepa_logs"
