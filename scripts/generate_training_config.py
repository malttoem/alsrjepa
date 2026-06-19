#!/usr/bin/env python3
"""
Quick config generator for ALSRJEPA training on different platforms.
Usage: python scripts/generate_training_config.py [platform]

Supported platforms:
  - colab (Google Colab - FREE GPU T4)
  - kaggle (Kaggle - FREE GPU P100)
  - aws_free (AWS EC2 Free Tier - CPU)
  - gcp (Google Cloud Free Trial - V100)
  - runpod (RunPod - A100)
  - local_cpu (Local Computer - CPU)
  - local_gpu (Local Computer - GPU)
  - production (Multi-GPU Data Center)
"""

import yaml
import sys
import argparse
from pathlib import Path

def load_presets():
    """Load all preset configurations."""
    preset_file = Path(__file__).parent.parent / 'training_configs_presets.yaml'
    with open(preset_file, 'r') as f:
        return yaml.safe_load(f)

def generate_config(platform: str, output_file: str = None):
    """Generate training config for specified platform."""
    presets = load_presets()
    
    if platform not in presets:
        print(f"❌ Unknown platform: {platform}")
        print(f"\nAvailable platforms:")
        for p in presets.keys():
            print(f"  - {p}")
        sys.exit(1)
    
    config = presets[platform]
    
    if output_file is None:
        output_file = f"training_config_{platform}.yaml"
    
    with open(output_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"✅ Configuration created: {output_file}")
    print(f"\nPlatform: {platform}")
    print(f"  Model Latent Dim: {config['model']['latent_dim']}")
    print(f"  Batch Size: {config['training']['batch_size']}")
    print(f"  Epochs: {config['training']['epochs']}")
    print(f"  GPU: {config['training']['use_gpu']}")
    print(f"  Data Samples: {config['data']['num_samples']}")
    
    print(f"\n💡 Run training with:")
    print(f"   python src/train.py --config {output_file} --device {'cuda' if config['training']['use_gpu'] else 'cpu'}")

def list_platforms():
    """List all available platforms."""
    presets = load_presets()
    print("📊 Available Training Platforms:\n")
    
    for platform, config in presets.items():
        print(f"  {platform:20} - ", end="")
        print(f"Batch: {config['training']['batch_size']:4} | ", end="")
        print(f"Epochs: {config['training']['epochs']:4} | ", end="")
        print(f"GPU: {str(config['training']['use_gpu']):5} | ", end="")
        print(f"Samples: {config['data']['num_samples']}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate training configuration for ALSRJEPA',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        'platform',
        nargs='?',
        help='Training platform (see list below)'
    )
    
    parser.add_argument(
        '-o', '--output',
        help='Output config filename'
    )
    
    parser.add_argument(
        '-l', '--list',
        action='store_true',
        help='List all available platforms'
    )
    
    args = parser.parse_args()
    
    if args.list:
        list_platforms()
    elif args.platform:
        generate_config(args.platform, args.output)
    else:
        parser.print_help()
        print("\n" + "="*60)
        list_platforms()
