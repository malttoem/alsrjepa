# Training Guide

This guide covers training and fine-tuning ALSRJEPA models on your own data.

## Prerequisites

- GPU with 8GB+ VRAM (recommended)
- Python 3.10+
- Training data prepared (see Data Preparation section)

## Quick Start

### 1. Prepare Your Data

```python
# prepare_data.py
import torch
from torch.utils.data import Dataset, DataLoader

class CustomDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# Load your data
train_data = torch.randn(1000, 768)  # Replace with real data
train_labels = torch.randint(0, 10, (1000,))

train_dataset = CustomDataset(train_data, train_labels)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
```

### 2. Create Training Script

```python
# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.integrated_model import IntegratedALSRJEPA
import argparse
from tqdm import tqdm

def train_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    
    for batch_idx, (data, target) in enumerate(tqdm(train_loader)):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        results = model(data, modality='text')
        output = results['final_output']
        
        # Compute loss
        loss = criterion(output, target)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader)

def evaluate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            
            results = model(data, modality='text')
            output = results['final_output']
            
            loss = criterion(output, target)
            total_loss += loss.item()
            
            # Compute accuracy
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    
    avg_loss = total_loss / len(val_loader)
    accuracy = correct / len(val_loader.dataset)
    
    return avg_loss, accuracy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/model.pt')
    args = parser.parse_args()
    
    # Initialize model
    config = {
        'latent_dim': 512,
        'action_dim': 32,
        'memory_size': 1000,
        'max_recursion': 5  # Reduced for training speed
    }
    model = IntegratedALSRJEPA(config).to(args.device)
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2)
    
    # Dummy data loaders (replace with real data)
    from torch.utils.data import TensorDataset
    train_data = torch.randn(1000, 768)
    train_labels = torch.randint(0, 10, (1000,))
    val_data = torch.randn(200, 768)
    val_labels = torch.randint(0, 10, (200,))
    
    train_dataset = TensorDataset(train_data, train_labels)
    val_dataset = TensorDataset(val_data, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    
    # Training loop
    best_val_loss = float('inf')
    patience = 3
    patience_counter = 0
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss = train_epoch(model, train_loader, optimizer, criterion, args.device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, args.device)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}")
        
        scheduler.step(val_loss)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), args.checkpoint)
            print(f"✓ Model saved to {args.checkpoint}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping after {epoch+1} epochs")
                break
    
    print("\nTraining complete!")

if __name__ == '__main__':
    main()
```

### 3. Run Training

```bash
python train.py \
    --epochs 20 \
    --batch-size 32 \
    --lr 1e-3 \
    --device cuda \
    --checkpoint ./checkpoints/model.pt
```

## Advanced Training

### Mixed Precision Training (Faster, Lower Memory)

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for epoch in range(num_epochs):
    for data, target in train_loader:
        optimizer.zero_grad()
        
        # Forward with mixed precision
        with autocast():
            results = model(data, modality='text')
            output = results['final_output']
            loss = criterion(output, target)
        
        # Backward with scaled loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
```

### Distributed Training (Multiple GPUs)

```python
import torch.nn.parallel as parallel
import torch.distributed as dist

# Initialize
dist.init_process_group("nccl")

# Wrap model
model = IntegratedALSRJEPA(config).to(rank)
model = parallel.DistributedDataParallel(model, device_ids=[rank])

# Use DistributedSampler
from torch.utils.data.distributed import DistributedSampler
sampler = DistributedSampler(train_dataset)
train_loader = DataLoader(train_dataset, sampler=sampler, batch_size=32)

# Train as usual
```

Run with:
```bash
torchrun --nproc_per_node=4 train.py
```

### Custom Loss Function

```python
class ALSRJEPALoss(nn.Module):
    """Custom loss combining reconstruction, contrastive, and causal losses."""
    
    def __init__(self, alpha=0.3, beta=0.3, gamma=0.4):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        self.recon_loss = nn.MSELoss()
        self.contrastive_loss = nn.CosineSimilarity()
        self.causal_loss = nn.CrossEntropyLoss()
    
    def forward(self, output, target, latent, target_latent):
        # Reconstruction
        L_recon = self.recon_loss(output, target)
        
        # Contrastive
        L_contrastive = 1 - self.contrastive_loss(latent, target_latent).mean()
        
        # Causal
        L_causal = self.causal_loss(output, target)
        
        return self.alpha * L_recon + self.beta * L_contrastive + self.gamma * L_causal

criterion = ALSRJEPALoss()
```

## Fine-tuning Pre-trained Models

### Load Checkpoint

```python
# Load and fine-tune
model = IntegratedALSRJEPA(config)
checkpoint = torch.load('checkpoints/pretrained.pt')
model.load_state_dict(checkpoint)

# Freeze some layers
for param in model.latent_encoders.parameters():
    param.requires_grad = False

# Fine-tune on new data
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4  # Lower learning rate
)

# Train as usual...
```

## Hyperparameter Tuning

### Grid Search

```python
import itertools
from sklearn.metrics import accuracy_score

param_grid = {
    'latent_dim': [256, 512],
    'learning_rate': [1e-3, 1e-4],
    'batch_size': [16, 32, 64],
    'max_recursion': [5, 10]
}

results = []

for params in itertools.product(*param_grid.values()):
    config = dict(zip(param_grid.keys(), params))
    print(f"\nTesting: {config}")
    
    model = IntegratedALSRJEPA(config)
    # ... train and evaluate ...
    
    results.append({
        'config': config,
        'val_accuracy': val_acc
    })

# Find best
best = max(results, key=lambda x: x['val_accuracy'])
print(f"\nBest config: {best['config']}")
print(f"Best accuracy: {best['val_accuracy']:.4f}")
```

### Optuna (Bayesian Optimization)

```python
import optuna

def objective(trial):
    config = {
        'latent_dim': trial.suggest_int('latent_dim', 128, 1024),
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2),
        'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64]),
    }
    
    model = IntegratedALSRJEPA(config)
    # ... train and evaluate ...
    
    return val_accuracy

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)

print(f"Best params: {study.best_params}")
```

## Monitoring Training

### TensorBoard

```bash
# Terminal 1: Run training with logging
python train.py --log-dir ./logs

# Terminal 2: Launch TensorBoard
tensorboard --logdir ./logs --port 6006
```

In training script:
```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('./logs')

# In training loop:
writer.add_scalar('Loss/train', train_loss, epoch)
writer.add_scalar('Loss/val', val_loss, epoch)
writer.add_scalar('Accuracy/val', val_acc, epoch)
```

### W&B (Weights & Biases)

```python
import wandb

wandb.init(project='alsrjepa', name='experiment-1')
wandb.config.update({'lr': 1e-3, 'batch_size': 32})

for epoch in range(num_epochs):
    # ... train ...
    wandb.log({
        'epoch': epoch,
        'train_loss': train_loss,
        'val_loss': val_loss,
        'val_accuracy': val_acc
    })
```

## Data Augmentation

```python
from torchvision import transforms

augmentation = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.GaussianBlur(kernel_size=3),
    transforms.RandomPerspective(distortion_scale=0.2),
])

# Apply in dataset
class AugmentedDataset(Dataset):
    def __init__(self, data, labels, augment=False):
        self.data = data
        self.labels = labels
        self.augment = augment
    
    def __getitem__(self, idx):
        x = self.data[idx]
        if self.augment:
            x = augmentation(x)
        return x, self.labels[idx]
```

## Saving and Loading

### Save Checkpoint

```python
checkpoint = {
    'epoch': epoch,
    'model_state': model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'config': model.config,
    'val_accuracy': val_acc
}
torch.save(checkpoint, 'checkpoint.pt')
```

### Resume Training

```python
checkpoint = torch.load('checkpoint.pt')
model.load_state_dict(checkpoint['model_state'])
optimizer.load_state_dict(checkpoint['optimizer_state'])
start_epoch = checkpoint['epoch'] + 1
```

## Best Practices

1. **Data Split**: 70% train, 15% val, 15% test
2. **Normalization**: Normalize input data before training
3. **Early Stopping**: Stop when validation loss plateaus
4. **Learning Rate Scheduling**: Use schedulers for adaptive learning rates
5. **Regularization**: Use dropout, L1/L2 to prevent overfitting
6. **Validation Frequency**: Validate every epoch (or less frequently for large datasets)
7. **Checkpointing**: Save model every epoch and keep the best
8. **Batch Size**: Start with 32, adjust based on GPU memory
9. **Learning Rate**: Start with 1e-3, reduce if diverging

## Troubleshooting

### Loss not decreasing

```python
# Check learning rate
print(f"Current LR: {optimizer.param_groups[0]['lr']}")

# Reduce learning rate
optimizer.param_groups[0]['lr'] = 1e-4

# Check gradient flow
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad_norm={param.grad.norm():.4f}")
    else:
        print(f"{name}: no gradient")
```

### Out of memory

```python
# Reduce batch size or model size
config = {'latent_dim': 256, 'batch_size': 16}

# Enable gradient accumulation
accumulation_steps = 4
```

### Overfitting

```python
# Increase regularization
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

# Use dropout
config = {'dropout_rate': 0.5}

# Data augmentation
train_loader = DataLoader(augmented_dataset, batch_size=32)
```

## Next Steps

- See [GETTING_STARTED.md](GETTING_STARTED.md) for setup
- See [DEPLOYMENT.md](DEPLOYMENT.md) for deployment
- See [API.md](API.md) for full API reference

Questions? Open an issue on GitHub!
