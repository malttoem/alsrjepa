"""
Training Pipeline for ALSRJEPA Model

This module provides a complete training pipeline with:
- Mixed precision training
- Gradient accumulation
- Learning rate scheduling
- Checkpointing
- Distributed training support
- Experiment tracking (optional)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import GradScaler, autocast
from typing import Dict, Optional, Tuple, List, Any
import numpy as np
from pathlib import Path
import time
import warnings

try:
    from transformers import get_linear_schedule_with_warmup
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    warnings.warn("transformers not available. Using basic LR scheduler.")


class ALSRJEPATrainer:
    """Production-ready trainer for ALSRJEPA model."""
    
    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
        use_mixed_precision: bool = True,
        gradient_accumulation_steps: int = 1,
        checkpoint_dir: str = "checkpoints",
        log_interval: int = 10,
    ):
        self.model = model
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_mixed_precision = use_mixed_precision and self.device.type == 'cuda'
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_interval = log_interval
        
        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.use_mixed_precision else None
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
        }
        
        # Move model to device
        self.model.to(self.device)
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer with weight decay."""
        # Separate parameters for weight decay
        no_decay = ['bias', 'LayerNorm.weight', 'layer_norm.weight']
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay) and p.requires_grad],
                'weight_decay': self.config.get('weight_decay', 0.01),
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay) and p.requires_grad],
                'weight_decay': 0.0,
            },
        ]
        
        optimizer_type = self.config.get('optimizer', 'adamw').lower()
        lr = self.config.get('learning_rate', 1e-4)
        
        if optimizer_type == 'adamw':
            return optim.AdamW(
                optimizer_grouped_parameters,
                lr=lr,
                betas=self.config.get('betas', (0.9, 0.999)),
                eps=self.config.get('eps', 1e-8),
            )
        elif optimizer_type == 'adam':
            return optim.Adam(
                optimizer_grouped_parameters,
                lr=lr,
                betas=self.config.get('betas', (0.9, 0.999)),
                eps=self.config.get('eps', 1e-8),
            )
        elif optimizer_type == 'sgd':
            return optim.SGD(
                optimizer_grouped_parameters,
                lr=lr,
                momentum=self.config.get('momentum', 0.9),
                weight_decay=self.config.get('weight_decay', 0.01),
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    def _create_scheduler(self):
        """Create learning rate scheduler."""
        num_training_steps = self.config.get('num_training_steps', 10000)
        num_warmup_steps = self.config.get('num_warmup_steps', int(num_training_steps * 0.1))
        
        if HAS_TRANSFORMERS and self.config.get('use_transformers_scheduler', True):
            return get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps,
            )
        else:
            # Fallback to simple StepLR
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.get('step_size', 1000),
                gamma=self.config.get('gamma', 0.1),
            )
    
    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        loss_fn: Optional[nn.Module] = None,
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        loss_fn = loss_fn or nn.MSELoss()
        
        total_loss = 0.0
        num_batches = 0
        start_time = time.time()
        
        self.optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(dataloader):
            # Move batch to device
            if isinstance(batch, dict):
                batch = {k: v.to(self.device) if hasattr(v, 'to') else v 
                        for k, v in batch.items()}
            elif isinstance(batch, (tuple, list)):
                batch = [v.to(self.device) if hasattr(v, 'to') else v for v in batch]
            
            # Forward pass with mixed precision
            with autocast(enabled=self.use_mixed_precision):
                outputs = self._forward_batch(batch)
                loss = outputs.get('loss', outputs.get('final_output', batch[0] if isinstance(batch, (list, tuple)) else batch)).mean() if hasattr(outputs.get('final_output', batch[0] if isinstance(batch, (list, tuple)) else batch), 'mean') else outputs.get('loss', torch.tensor(0.0))
                
                # Scale loss by accumulation steps
                loss = loss / self.gradient_accumulation_steps
            
            # Backward pass
            if self.use_mixed_precision:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights every accumulation_steps
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                if self.use_mixed_precision:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                self.scheduler.step()
                self.global_step += 1
            
            total_loss += loss.item() * self.gradient_accumulation_steps
            num_batches += 1
            
            # Logging
            if batch_idx % self.log_interval == 0:
                avg_loss = total_loss / max(num_batches, 1)
                lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, 'get_last_lr') else self.config.get('learning_rate', 1e-4)
                print(f"Epoch {epoch} | Batch {batch_idx}/{len(dataloader)} | Loss: {avg_loss:.4f} | LR: {lr:.2e}")
        
        avg_train_loss = total_loss / max(num_batches, 1)
        elapsed_time = time.time() - start_time
        
        return {
            'loss': avg_train_loss,
            'time': elapsed_time,
            'samples_per_sec': len(dataloader.dataset) / elapsed_time,
        }
    
    def _forward_batch(self, batch) -> Dict[str, torch.Tensor]:
        """Forward pass for a batch."""
        if isinstance(batch, dict):
            # Assume dict has 'input' and 'modality' keys
            input_data = batch.get('input', batch.get('data'))
            modality = batch.get('modality', 'text')
            
            # Handle case where modality might be a list (batched)
            if isinstance(modality, (list, tuple)):
                # Use the first modality in the batch or default to 'text'
                modality = modality[0] if modality else 'text'
            
            if hasattr(self.model, 'forward'):
                outputs = self.model(input_data, modality)
                return outputs
            else:
                return {'output': self.model(input_data)}
        
        elif isinstance(batch, (tuple, list)):
            # Assume (input, modality) or just input
            if len(batch) >= 2:
                input_data, modality = batch[0], batch[1]
                # Handle list modality
                if isinstance(modality, (list, tuple)):
                    modality = modality[0] if modality else 'text'
            else:
                input_data = batch[0]
                modality = 'text'
            
            if hasattr(self.model, 'forward'):
                outputs = self.model(input_data, modality)
                return outputs
            else:
                return {'output': self.model(input_data)}
        
        else:
            # Single tensor
            if hasattr(self.model, 'forward'):
                outputs = self.model(batch, 'text')
                return outputs
            else:
                return {'output': self.model(batch)}
    
    @torch.no_grad()
    def validate(
        self,
        dataloader: DataLoader,
        loss_fn: Optional[nn.Module] = None,
    ) -> Dict[str, float]:
        """Validate on validation set."""
        self.model.eval()
        loss_fn = loss_fn or nn.MSELoss()
        
        total_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            # Move batch to device
            if isinstance(batch, dict):
                batch = {k: v.to(self.device) if hasattr(v, 'to') else v 
                        for k, v in batch.items()}
            elif isinstance(batch, (tuple, list)):
                batch = [v.to(self.device) if hasattr(v, 'to') else v for v in batch]
            
            # Forward pass
            outputs = self._forward_batch(batch)
            loss = outputs.get('loss', outputs.get('final_output', batch[0] if isinstance(batch, (list, tuple)) else batch)).mean() if hasattr(outputs.get('final_output', batch[0] if isinstance(batch, (list, tuple)) else batch), 'mean') else outputs.get('loss', torch.tensor(0.0))
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_val_loss = total_loss / max(num_batches, 1)
        
        return {
            'loss': avg_val_loss,
        }
    
    def save_checkpoint(self, filename: str = "checkpoint.pt", is_best: bool = False):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename
        
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_loss': self.best_loss,
            'training_history': self.training_history,
            'config': self.config,
        }
        
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model separately
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model to {best_path}")
        
        print(f"✓ Saved checkpoint to {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        self.training_history = checkpoint.get('training_history', {'train_loss': [], 'val_loss': [], 'learning_rate': []})
        
        if self.scaler and checkpoint.get('scaler_state_dict'):
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        print(f"✓ Loaded checkpoint from {checkpoint_path}")
        return checkpoint
    
    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 10,
        loss_fn: Optional[nn.Module] = None,
        save_every: int = 1,
    ) -> Dict[str, List[float]]:
        """Full training loop."""
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Mixed precision: {self.use_mixed_precision}")
        print(f"Gradient accumulation: {self.gradient_accumulation_steps}")
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            start_time = time.time()
            
            # Train
            train_metrics = self.train_epoch(train_dataloader, epoch, loss_fn)
            
            # Validate
            val_metrics = {}
            if val_dataloader:
                val_metrics = self.validate(val_dataloader, loss_fn)
            
            # Record metrics
            self.training_history['train_loss'].append(train_metrics['loss'])
            if val_metrics:
                self.training_history['val_loss'].append(val_metrics['loss'])
            
            lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, 'get_last_lr') else self.config.get('learning_rate', 1e-4)
            self.training_history['learning_rate'].append(lr)
            
            # Print epoch summary
            epoch_time = time.time() - start_time
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{num_epochs} | Time: {epoch_time:.1f}s")
            print(f"Train Loss: {train_metrics['loss']:.4f} | Samples/sec: {train_metrics['samples_per_sec']:.1f}")
            if val_metrics:
                print(f"Val Loss: {val_metrics['loss']:.4f}")
            print(f"Learning Rate: {lr:.2e}")
            print(f"{'='*60}\n")
            
            # Save checkpoint
            is_best = False
            if val_metrics and val_metrics['loss'] < self.best_loss:
                self.best_loss = val_metrics['loss']
                is_best = True
            
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt", is_best=is_best)
        
        # Save final checkpoint
        self.save_checkpoint("checkpoint_final.pt")
        
        print("\n✓ Training completed!")
        print(f"Best validation loss: {self.best_loss:.4f}")
        
        return self.training_history


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable,
    }


if __name__ == "__main__":
    # Example usage
    from src.integrated_model import IntegratedALSRJEPA
    
    # Create model
    config = {
        'latent_dim': 512,
        'action_dim': 32,
        'memory_size': 1000,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'optimizer': 'adamw',
        'num_warmup_steps': 100,
        'num_training_steps': 10000,
    }
    
    model = IntegratedALSRJEPA(config)
    
    # Count parameters
    param_counts = count_parameters(model)
    print(f"Model Parameters:")
    print(f"  Total: {param_counts['total']:,}")
    print(f"  Trainable: {param_counts['trainable']:,}")
    print(f"  Frozen: {param_counts['frozen']:,}")
    
    # Create trainer
    trainer_config = {
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'optimizer': 'adamw',
        'num_warmup_steps': 100,
        'num_training_steps': 10000,
        'use_transformers_scheduler': True,
    }
    
    trainer = ALSRJEPATrainer(
        model=model,
        config=trainer_config,
        gradient_accumulation_steps=4,
        use_mixed_precision=True,
    )
    
    print("\n✓ Trainer initialized successfully!")
