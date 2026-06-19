"""
Training Script for ALSRJEPA Model

This script demonstrates how to train the Integrated ALSRJEPA model
with a simple synthetic dataset for testing purposes.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
import numpy as np
from pathlib import Path

from src.integrated_model import IntegratedALSRJEPA
from src.training import ALSRJEPATrainer, count_parameters
from latent_space.encoder import OmniModalEncoder


class SyntheticDataset(Dataset):
    """Synthetic dataset for training demonstration.
    
    For simplicity, we'll use only 'text' modality with pre-encoded latent vectors.
    The input should match the expected input size of the fallback text encoder (768).
    """
    
    def __init__(self, num_samples: int = 1000, latent_dim: int = 512, input_dim: int = 768):
        self.num_samples = num_samples
        self.latent_dim = latent_dim
        self.input_dim = input_dim
        
        # Generate synthetic data - all as 'text' modality for simplicity
        # Input dim should be 768 to match the fallback text encoder
        self.inputs = torch.randn(num_samples, input_dim)
        # Use single modality for all samples
        self.modality = 'text'
        
        # Target: some transformation of input (for reconstruction task)
        self.targets = torch.randn(num_samples, latent_dim) + torch.randn(num_samples, latent_dim) * 0.1
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Return single modality string, not a list
        return {
            'input': self.inputs[idx],
            'modality': self.modality,  # Always 'text'
            'target': self.targets[idx]
        }


def create_dataloaders(batch_size: int = 32, num_train: int = 800, num_val: int = 200):
    """Create train and validation dataloaders."""
    
    train_dataset = SyntheticDataset(num_samples=num_train)
    val_dataset = SyntheticDataset(num_samples=num_val)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader


class ReconstructionLoss(nn.Module):
    """Simple reconstruction loss for JEPA-style training."""
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, outputs: dict, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute reconstruction loss.
        
        Args:
            outputs: Model output dict with 'final_output' or 'latent_encoding'
            targets: Target tensor
        
        Returns:
            Loss value
        """
        # Try to get the main output from the model
        if 'final_output' in outputs:
            pred = outputs['final_output']
        elif 'latent_encoding' in outputs:
            pred = outputs['latent_encoding']
        elif 'causal_output' in outputs:
            pred = outputs['causal_output']
        else:
            # Fallback: use first tensor output
            pred = [v for v in outputs.values() if isinstance(v, torch.Tensor)][0]
        
        # Ensure shapes match
        if pred.shape != targets.shape:
            # Adapt prediction to target shape
            if pred.dim() > targets.dim():
                pred = pred.mean(dim=tuple(range(1, pred.dim() - targets.dim() + 1)))
            elif pred.dim() < targets.dim():
                pred = pred.unsqueeze(-1).expand_as(targets)
            else:
                # Same dimensions but different size - interpolate or truncate
                min_dim = min(pred.shape[-1], targets.shape[-1])
                pred = pred[..., :min_dim]
                targets = targets[..., :min_dim]
        
        return nn.functional.mse_loss(pred, targets, reduction=self.reduction)


def train_model(
    num_epochs: int = 5,
    batch_size: int = 16,
    latent_dim: int = 512,
    action_dim: int = 32,
    learning_rate: float = 1e-4,
    checkpoint_dir: str = "checkpoints",
    use_mixed_precision: bool = False,
    input_dim: int = 768,
    num_train: int = 100,  # Reduced for faster testing
    num_val: int = 20,
):
    """
    Main training function.
    
    Args:
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        latent_dim: Dimension of latent space
        action_dim: Dimension of action space
        learning_rate: Learning rate
        checkpoint_dir: Directory to save checkpoints
        use_mixed_precision: Whether to use mixed precision training
    """
    
    print("=" * 70)
    print("ALSRJEPA Training Script")
    print("=" * 70)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print()
    
    # Create model configuration
    config = {
        'latent_dim': latent_dim,
        'action_dim': action_dim,
        'memory_size': 100,
        'num_agents': 3,
        'htm_levels': 2,
        'liquid_layers': 2,
        'mcts_simulations': 20,
        'autogen_enabled': False,
        'learning_rate': learning_rate,
        'weight_decay': 0.01,
        'optimizer': 'adamw',
        'num_warmup_steps': 100,
        'num_training_steps': num_epochs * 800 // batch_size,  # Approximate
    }
    
    print("Creating Integrated ALSRJEPA model...")
    model = IntegratedALSRJEPA(config)
    model.to(device)
    
    # Count parameters
    param_counts = count_parameters(model)
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {param_counts['total']:,}")
    print(f"  Trainable parameters: {param_counts['trainable']:,}")
    print(f"  Frozen parameters: {param_counts['frozen']:,}")
    print()
    
    # Create dataloaders
    print("Creating datasets and dataloaders...")
    train_loader, val_loader = create_dataloaders(
        batch_size=batch_size,
        num_train=num_train,
        num_val=num_val
    )
    print(f"  Training samples: {len(train_loader.dataset)}")
    print(f"  Validation samples: {len(val_loader.dataset)}")
    print(f"  Batch size: {batch_size}")
    print(f"  Batches per epoch: {len(train_loader)}")
    print()
    
    # Create trainer
    print("Initializing trainer...")
    trainer = ALSRJEPATrainer(
        model=model,
        config=config,
        device=device,
        use_mixed_precision=use_mixed_precision,
        gradient_accumulation_steps=1,
        checkpoint_dir=checkpoint_dir,
        log_interval=2,
    )
    print(f"  Mixed precision: {use_mixed_precision}")
    print(f"  Gradient accumulation: 1")
    print(f"  Checkpoint directory: {checkpoint_dir}")
    print()
    
    # Create loss function
    loss_fn = ReconstructionLoss()
    
    # Start training
    print("=" * 70)
    print(f"Starting training for {num_epochs} epochs...")
    print("=" * 70)
    print()
    
    try:
        history = trainer.train(
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            num_epochs=num_epochs,
            loss_fn=loss_fn,
            save_every=1,
        )
        
        # Print final summary
        print("\n" + "=" * 70)
        print("Training Completed!")
        print("=" * 70)
        print(f"\nFinal Training Loss: {history['train_loss'][-1]:.4f}")
        if history['val_loss']:
            print(f"Final Validation Loss: {history['val_loss'][-1]:.4f}")
            print(f"Best Validation Loss: {trainer.best_loss:.4f}")
        print(f"\nCheckpoints saved to: {Path(checkpoint_dir).absolute()}")
        print()
        
        return model, trainer, history
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        trainer.save_checkpoint("checkpoint_interrupted.pt")
        print("Checkpoint saved.")
        return model, trainer, trainer.training_history
    
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        raise


def evaluate_model(model, test_loader, device):
    """Evaluate trained model on test set."""
    print("\nEvaluating model...")
    model.eval()
    
    total_loss = 0.0
    num_batches = 0
    loss_fn = ReconstructionLoss()
    
    with torch.no_grad():
        for batch in test_loader:
            # Move to device
            input_data = batch['input'].to(device)
            modality = batch['modality'][0]  # Use first modality
            target = batch['target'].to(device)
            
            # Forward pass
            outputs = model(input_data, modality)
            
            # Compute loss
            loss = loss_fn(outputs, target)
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / max(num_batches, 1)
    print(f"Test Loss: {avg_loss:.4f}")
    return avg_loss


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train ALSRJEPA Model")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--latent-dim", type=int, default=512, help="Latent dimension")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Checkpoint directory")
    parser.add_argument("--mixed-precision", action="store_true", help="Use mixed precision training")
    parser.add_argument("--num-train", type=int, default=100, help="Number of training samples")
    parser.add_argument("--num-val", type=int, default=20, help="Number of validation samples")
    
    args = parser.parse_args()
    
    # Run training
    model, trainer, history = train_model(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        learning_rate=args.lr,
        checkpoint_dir=args.checkpoint_dir,
        use_mixed_precision=args.mixed_precision,
        num_train=args.num_train,
        num_val=args.num_val,
    )
    
    # Optional: Evaluate on test set
    # test_loader = create_dataloaders(batch_size=args.batch_size, num_train=0, num_val=200)[1]
    # evaluate_model(model, test_loader, trainer.device)
    
    print("\n✓ Training script completed successfully!")
    print("\nNext steps:")
    print("1. Inspect checkpoints in:", Path(args.checkpoint_dir).absolute())
    print("2. Load best model: python examples/load_model.py")
    print("3. Run inference: python examples/inference.py")
    print()
