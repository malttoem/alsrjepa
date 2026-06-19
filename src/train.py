"""
Training script for ALSRJEPA model with GPU/distributed support.
"""

import sys
import os
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import argparse
import logging
from datetime import datetime
from typing import Dict, Any, Optional
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.nn.parallel import DataParallel, DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False

from src.integrated_model import IntegratedALSRJEPA


# Configure logging
def setup_logging(log_dir: Path, experiment_name: str) -> logging.Logger:
    """Setup logging configuration."""
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging to {log_file}")
    return logger


class DummyDataset:
    """Generate synthetic training data."""
    
    def __init__(self, num_samples: int = 1000, input_dim: int = 768, latent_dim: int = 512):
        self.num_samples = num_samples
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.inputs = torch.randn(num_samples, input_dim)
        self.targets = torch.randn(num_samples, latent_dim)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


class TrainingConfig:
    """Training configuration manager."""
    
    def __init__(self, config_path: Optional[str] = None, **kwargs):
        """Load or create training config."""
        self.defaults = {
            'model': {
                'latent_dim': 512,
                'action_dim': 32,
                'htm_levels': 3,
                'liquid_layers': 2,
                'autogen_enabled': False,
            },
            'training': {
                'batch_size': 32,
                'learning_rate': 1e-4,
                'weight_decay': 1e-5,
                'epochs': 100,
                'warmup_steps': 1000,
                'gradient_accumulation_steps': 1,
                'max_grad_norm': 1.0,
            },
            'data': {
                'num_samples': 10000,
                'input_dim': 768,
                'val_split': 0.1,
                'test_split': 0.1,
                'num_workers': 4,
            },
            'logging': {
                'log_interval': 100,
                'save_interval': 1000,
                'tensorboard': True,
            },
            'hardware': {
                'use_gpu': True,
                'use_mixed_precision': True,
                'distributed': False,
                'num_gpus': 1,
            },
            'paths': {
                'checkpoint_dir': './checkpoints',
                'log_dir': './logs',
                'data_dir': './data',
            }
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                loaded = yaml.safe_load(f) or {}
                self._merge_dicts(self.defaults, loaded)
        
        # Override with kwargs
        for key, value in kwargs.items():
            if key in self.defaults and isinstance(self.defaults[key], dict):
                self.defaults[key].update(value)
            else:
                self.defaults[key] = value
        
        self.config = self.defaults
    
    @staticmethod
    def _merge_dicts(base: Dict[str, Any], updates: Dict[str, Any]) -> None:
        """Recursively merge update dict into base dict."""
        for key, value in updates.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                TrainingConfig._merge_dicts(base[key], value)
            else:
                base[key] = value
    
    def __getitem__(self, key: str) -> Any:
        """Access config values."""
        keys = key.split('.')
        value = self.config
        for k in keys:
            value = value[k]
        return value
    
    def __repr__(self) -> str:
        """Pretty print config."""
        return yaml.dump(self.config, default_flow_style=False)


class ALSRJEPATrainer:
    """Trainer for ALSRJEPA model with GPU support."""
    
    def __init__(self, config: TrainingConfig, device: str = 'cuda'):
        self.config = config
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.logger = setup_logging(
            Path(config['paths.log_dir']),
            'alsrjepa_training'
        )
        
        self.logger.info(f"Using device: {self.device}")
        self.logger.info(f"GPU available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            self.logger.info(f"GPU name: {torch.cuda.get_device_name(0)}")
        
        # Setup paths
        self.checkpoint_dir = Path(config['paths.checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model
        self.model = IntegratedALSRJEPA(
            {
                'latent_dim': config['model.latent_dim'],
                'action_dim': config['model.action_dim'],
                'htm_levels': config['model.htm_levels'],
                'autogen_enabled': config['model.autogen_enabled'],
            }
        )
        self.model = self.model.to(self.device)
        
        # Multi-GPU support
        if torch.cuda.device_count() > 1 and config['hardware.distributed']:
            self.logger.info(f"Using {torch.cuda.device_count()} GPUs")
            self.model = DataParallel(self.model)
        
        # Optimizer and scheduler
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['training.learning_rate'],
            weight_decay=config['training.weight_decay']
        )
        
        total_steps = config['training.epochs'] * 100  # Rough estimate
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=config['training.warmup_steps'],
            T_mult=2
        )
        
        # Mixed precision
        self.use_amp = AMP_AVAILABLE and config['hardware.use_mixed_precision']
        self.scaler = GradScaler() if self.use_amp else None
        if self.use_amp:
            self.logger.info("Using mixed precision training")
        
        # TensorBoard
        if config['logging.tensorboard']:
            self.writer = SummaryWriter(
                log_dir=Path(config['paths.log_dir']) / 'tensorboard'
            )
        else:
            self.writer = None
        
        self.global_step = 0
        self.logger.info("Trainer initialized successfully")
    
    def create_dataloaders(self):
        """Create training, validation, and test dataloaders."""
        dataset = DummyDataset(
            num_samples=self.config['data.num_samples'],
            input_dim=self.config['data.input_dim'],
            latent_dim=self.config['model.latent_dim']  # Use model's latent_dim, not 512
        )
        
        total_size = len(dataset)
        val_size = int(total_size * self.config['data.val_split'])
        test_size = int(total_size * self.config['data.test_split'])
        train_size = total_size - val_size - test_size
        
        train_ds, val_ds, test_ds = random_split(
            dataset,
            [train_size, val_size, test_size]
        )
        
        self.train_loader = DataLoader(
            train_ds,
            batch_size=self.config['training.batch_size'],
            shuffle=True,
            num_workers=self.config['data.num_workers'],
            pin_memory=True if self.device == 'cuda' else False,
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            val_ds,
            batch_size=self.config['training.batch_size'] * 2,
            shuffle=False,
            num_workers=self.config['data.num_workers'],
            pin_memory=True if self.device == 'cuda' else False
        )
        
        self.test_loader = DataLoader(
            test_ds,
            batch_size=self.config['training.batch_size'] * 2,
            shuffle=False,
            num_workers=self.config['data.num_workers'],
            pin_memory=True if self.device == 'cuda' else False
        )
        
        self.logger.info(
            f"Dataset split - Train: {train_size}, Val: {val_size}, Test: {test_size}"
        )
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    outputs = self.model(inputs, modality='text')
                    loss = nn.functional.mse_loss(
                        outputs['final_output'], targets
                    )
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
            else:
                outputs = self.model(inputs, modality='text')
                loss = nn.functional.mse_loss(
                    outputs['final_output'], targets
                )
                loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['training.max_grad_norm']
            )
            
            if self.use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            self.scheduler.step()
            
            total_loss += loss.item()
            self.global_step += 1
            
            # Logging
            if (batch_idx + 1) % self.config['logging.log_interval'] == 0:
                avg_loss = total_loss / (batch_idx + 1)
                self.logger.info(
                    f"Epoch {epoch} [{batch_idx + 1}/{len(self.train_loader)}] "
                    f"Loss: {avg_loss:.6f}"
                )
                
                if self.writer:
                    self.writer.add_scalar('train/loss', avg_loss, self.global_step)
                    self.writer.add_scalar(
                        'train/lr',
                        self.optimizer.param_groups[0]['lr'],
                        self.global_step
                    )
            
            # Checkpoint
            if (batch_idx + 1) % self.config['logging.save_interval'] == 0:
                self.save_checkpoint(epoch, batch_idx)
        
        return total_loss / len(self.train_loader)
    
    def validate(self) -> float:
        """Validate model."""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs, modality='text')
                loss = nn.functional.mse_loss(
                    outputs['final_output'], targets
                )
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        
        if self.writer:
            self.writer.add_scalar('val/loss', avg_loss, self.global_step)
        
        return avg_loss
    
    def save_checkpoint(self, epoch: int, batch: int):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'batch': batch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config.config,
        }
        
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch{epoch}_batch{batch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Keep only last 3 checkpoints
        checkpoints = sorted(self.checkpoint_dir.glob("checkpoint_*.pt"))
        if len(checkpoints) > 3:
            for old_ckpt in checkpoints[:-3]:
                old_ckpt.unlink()
        
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        
        self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
    
    def train(self):
        """Full training loop."""
        self.logger.info("Starting training...")
        
        self.create_dataloaders()
        
        best_val_loss = float('inf')
        
        for epoch in range(self.config['training.epochs']):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            
            self.logger.info(
                f"Epoch {epoch} - "
                f"Train Loss: {train_loss:.6f}, "
                f"Val Loss: {val_loss:.6f}"
            )
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_checkpoint = self.checkpoint_dir / "best_model.pt"
                torch.save(self.model.state_dict(), best_checkpoint)
                self.logger.info(f"Best model saved: {best_checkpoint}")
        
        self.logger.info("Training completed!")
        
        if self.writer:
            self.writer.close()
    
    def test(self):
        """Test model."""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs, modality='text')
                loss = nn.functional.mse_loss(
                    outputs['final_output'], targets
                )
                total_loss += loss.item()
        
        test_loss = total_loss / len(self.test_loader)
        self.logger.info(f"Test Loss: {test_loss:.6f}")
        
        return test_loss


def main():
    """Main training entry point."""
    parser = argparse.ArgumentParser(description='ALSRJEPA Training')
    parser.add_argument('--config', type=str, default='training_config.yaml',
                        help='Path to training config file')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--test-only', action='store_true',
                        help='Run test only')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Load config
    config = TrainingConfig(args.config)
    
    # Create trainer
    trainer = ALSRJEPATrainer(config, device=args.device)
    
    # Load checkpoint if provided
    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)
    
    # Train or test
    if args.test_only:
        trainer.create_dataloaders()
        trainer.test()
    else:
        trainer.train()


if __name__ == '__main__':
    main()
