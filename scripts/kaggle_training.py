#!/bin/bash
# Kaggle Notebook Setup Script
# Create a new Kaggle notebook and paste this code:

# Step 1: Setup
!pip install -q -e ../input/alsrjepa 2>/dev/null || pip install -q torch pyyaml
!git clone https://github.com/malttoem/alsrjepa.git
%cd alsrjepa

# Step 2: Check GPU
import torch
print(f"GPU Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Step 3: Create Kaggle-optimized config
import yaml

config = {
    'model': {'latent_dim': 512, 'action_dim': 32, 'htm_levels': 3},
    'training': {
        'batch_size': 128,  # P100 handles large batches
        'learning_rate': 1e-4,
        'epochs': 50,
        'use_gpu': True,
        'use_mixed_precision': True,
        'gradient_accumulation_steps': 1
    },
    'data': {
        'num_samples': 50000,
        'input_dim': 768,
        'val_split': 0.1,
        'test_split': 0.1
    },
    'logging': {
        'log_interval': 50,
        'checkpoint_dir': '/kaggle/working/checkpoints',
        'log_dir': '/kaggle/working/logs'
    },
    'hardware': {
        'num_workers': 4,
        'pin_memory': True
    }
}

os.makedirs('/kaggle/working/checkpoints', exist_ok=True)
os.makedirs('/kaggle/working/logs', exist_ok=True)

with open('training_config_kaggle.yaml', 'w') as f:
    yaml.dump(config, f)

print("✅ Configuration ready")

# Step 4: Train
!python src/train.py --config training_config_kaggle.yaml --device cuda

# Step 5: Download results
import shutil
shutil.make_archive('/kaggle/working/alsrjepa_results', 'zip', '/kaggle/working')
print("✅ Results saved to /kaggle/working/alsrjepa_results.zip")
