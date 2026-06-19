#!/usr/bin/env python3
"""
Omni-Modal Training Script - ALSRJEPA
Treina o modelo com todos os datasets omni-modais baixados
Suporte a treinamento misto, multi-task, e streaming em tempo real
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("training_omnimodal.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    import numpy as np
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.error("PyTorch not available. Install with: pip install torch")


class OmniModalDataset(Dataset):
    """Dataset unificado para dados omni-modais"""
    
    def __init__(self, processed_dir: str, modalities: List[str] = None, 
                 max_samples_per_modality: int = 10000):
        
        self.processed_dir = Path(processed_dir)
        self.modalities = modalities or ["text", "image", "audio", "video", "tabular", "multimodal"]
        self.max_samples = max_samples_per_modality
        
        # Load all data
        self.samples = []
        self._load_all_data()
        
        logger.info(f"Loaded {len(self.samples)} total samples across {len(self.modalities)} modalities")
    
    def _load_all_data(self):
        """Carrega dados de todas as modalidades"""
        for modality in self.modalities:
            modality_dir = self.processed_dir / modality
            if not modality_dir.exists():
                continue
            
            logger.info(f"Loading {modality} data...")
            
            for dataset_path in modality_dir.iterdir():
                if dataset_path.is_dir():
                    processed_file = dataset_path / "processed.json"
                    if processed_file.exists():
                        try:
                            with open(processed_file, 'r') as f:
                                data = json.load(f)
                            
                            # Add modality tag
                            for sample in data[:self.max_samples]:
                                sample["_modality"] = modality
                                sample["_source"] = dataset_path.name
                            
                            self.samples.extend(data[:self.max_samples])
                            
                            logger.info(f"  Loaded {min(len(data), self.max_samples)} samples from {dataset_path.name}")
                        
                        except Exception as e:
                            logger.warning(f"Failed to load {processed_file}: {e}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        modality = sample.get("_modality", "unknown")
        
        # Prepare data based on modality
        if modality == "text":
            data = sample.get("text", "")
            # Tokenize (simple character-level for now)
            tokens = [ord(c) / 256.0 for c in data[:512]]
            tokens = tokens + [0] * (512 - len(tokens))
            return {"input": torch.tensor(tokens[:512], dtype=torch.float32), 
                    "modality": modality,
                    "metadata": sample.get("metadata", {})}
        
        elif modality == "image":
            data = sample.get("image", [])
            if isinstance(data, list) and len(data) > 0:
                img_array = np.array(data)
                # Flatten or use as-is depending on shape
                if len(img_array.shape) == 3:
                    img_flat = img_array.flatten()
                else:
                    img_flat = img_array
                return {"input": torch.tensor(img_flat[:10000], dtype=torch.float32),
                        "modality": modality,
                        "metadata": sample.get("metadata", {})}
        
        elif modality == "audio":
            data = sample.get("mfcc", [])
            if isinstance(data, list):
                mfcc_array = np.array(data).flatten()
                return {"input": torch.tensor(mfcc_array[:5000], dtype=torch.float32),
                        "modality": modality,
                        "metadata": sample.get("metadata", {})}
        
        elif modality == "video":
            frames = sample.get("frames", [])
            if isinstance(frames, list) and len(frames) > 0:
                # Sample first frame for simplicity
                first_frame = np.array(frames[0]).flatten()
                return {"input": torch.tensor(first_frame[:10000], dtype=torch.float32),
                        "modality": modality,
                        "metadata": sample.get("metadata", {})}
        
        elif modality == "tabular":
            # Extract numeric values
            values = [v for k, v in sample.items() if isinstance(v, (int, float))]
            if values:
                return {"input": torch.tensor(values[:1000], dtype=torch.float32),
                        "modality": modality,
                        "metadata": {k: v for k, v in sample.items() if not isinstance(v, (int, float))}}
        
        elif modality == "multimodal":
            # Handle multimodal data
            modalities_list = sample.get("modalities", [])
            if modalities_list:
                # Concatenate first modality data
                first_mod = modalities_list[0]
                data = first_mod.get("data", [])
                if isinstance(data, list):
                    data_array = np.array(data).flatten()
                    return {"input": torch.tensor(data_array[:5000], dtype=torch.float32),
                            "modality": "multimodal",
                            "metadata": {"types": [m["type"] for m in modalities_list]}}
        
        # Fallback
        return {"input": torch.zeros(1000, dtype=torch.float32),
                "modality": "unknown",
                "metadata": {}}


class OmniModalTrainer:
    """Treinador para modelo omni-modal"""
    
    def __init__(self, model, train_config: Dict = None):
        self.model = model
        self.config = train_config or {}
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        self.model.to(self.device)
        
        # Optimizer and loss
        lr = self.config.get("learning_rate", 1e-4)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        
        # Loss function (reconstruction loss for JEPA-style)
        self.criterion = nn.MSELoss()
        
        # Training stats
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "epoch_time": []
        }
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """Treina uma epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        start_time = time.time()
        
        for batch_idx, batch in enumerate(dataloader):
            try:
                inputs = batch["input"].to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                
                # Get model output (assumes model has encode/decode or forward method)
                if hasattr(self.model, 'encode'):
                    latent = self.model.encode(inputs)
                else:
                    latent = self.model(inputs)
                
                # Reconstruction (simplified - ideally should have decoder)
                if hasattr(self.model, 'decode'):
                    reconstruction = self.model.decode(latent)
                else:
                    # Simple projection back to input space
                    reconstruction = latent
                
                # Ensure same shape for loss
                min_len = min(inputs.shape[1], reconstruction.shape[1])
                loss = self.criterion(reconstruction[:, :min_len], inputs[:, :min_len])
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                if batch_idx % 100 == 0:
                    logger.info(f"  Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")
            
            except Exception as e:
                logger.warning(f"Error in batch {batch_idx}: {e}")
                continue
        
        avg_loss = total_loss / max(num_batches, 1)
        epoch_time = time.time() - start_time
        
        logger.info(f"Epoch complete | Avg Loss: {avg_loss:.4f} | Time: {epoch_time:.1f}s")
        
        return avg_loss
    
    def validate(self, dataloader: DataLoader) -> float:
        """Validação"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in dataloader:
                try:
                    inputs = batch["input"].to(self.device)
                    
                    if hasattr(self.model, 'encode'):
                        latent = self.model.encode(inputs)
                    else:
                        latent = self.model(inputs)
                    
                    if hasattr(self.model, 'decode'):
                        reconstruction = self.model.decode(latent)
                    else:
                        reconstruction = latent
                    
                    min_len = min(inputs.shape[1], reconstruction.shape[1])
                    loss = self.criterion(reconstruction[:, :min_len], inputs[:, :min_len])
                    
                    total_loss += loss.item()
                    num_batches += 1
                
                except Exception as e:
                    continue
        
        return total_loss / max(num_batches, 1)
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader = None, 
              epochs: int = 10, save_dir: str = "./checkpoints_omni") -> Dict:
        """Loop de treinamento completo"""
        
        logger.info("="*60)
        logger.info("STARTING OMNIMODAL TRAINING")
        logger.info("="*60)
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Train samples: {len(train_loader.dataset)}")
        if val_loader:
            logger.info(f"Val samples: {len(val_loader.dataset)}")
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            logger.info(f"\n{'='*60}")
            logger.info(f"EPOCH {epoch+1}/{epochs}")
            logger.info(f"{'='*60}")
            
            # Train
            train_loss = self.train_epoch(train_loader)
            self.history["train_loss"].append(train_loss)
            
            # Validate
            val_loss = None
            if val_loader:
                val_loss = self.validate(val_loader)
                self.history["val_loss"].append(val_loss)
                logger.info(f"Validation Loss: {val_loss:.4f}")
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'train_loss': train_loss,
                        'val_loss': val_loss,
                        'config': self.config
                    }, save_path / "best_model.pt")
                    logger.info(f"✓ Saved best model (val_loss: {val_loss:.4f})")
            
            # Save checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'config': self.config
            }, save_path / f"checkpoint_epoch_{epoch+1}.pt")
        
        # Save final model
        torch.save({
            'epoch': epochs - 1,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'config': self.config
        }, save_path / "checkpoint_final.pt")
        
        logger.info(f"\n{'='*60}")
        logger.info("TRAINING COMPLETE")
        logger.info(f"{'='*60}")
        logger.info(f"Best validation loss: {best_val_loss:.4f}")
        logger.info(f"Checkpoints saved to: {save_path}")
        
        return self.history


def main():
    parser = argparse.ArgumentParser(description="Train omni-modal ALSRJEPA model")
    parser.add_argument("--processed_dir", type=str, default="./data/processed", 
                       help="Directory with processed data")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints_omni",
                       help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--max_samples", type=int, default=10000, 
                       help="Max samples per modality")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--model_path", type=str, default=None,
                       help="Path to existing model checkpoint")
    
    args = parser.parse_args()
    
    if not HAS_TORCH:
        logger.error("Cannot train without PyTorch")
        return
    
    # Check if processed data exists
    processed_dir = Path(args.processed_dir)
    if not processed_dir.exists():
        logger.error(f"Processed data directory not found: {processed_dir}")
        logger.info("Please run download and preprocessing scripts first:")
        logger.info("  python scripts/download_all_datasets.py")
        logger.info("  python scripts/process_omnimodal_data.py")
        return
    
    # Load manifest to see what's available
    manifest_file = processed_dir / "omnimodal_manifest.json"
    if manifest_file.exists():
        with open(manifest_file, 'r') as f:
            manifest = json.load(f)
        logger.info(f"Found manifest with {manifest.get('total_samples', 0)} total samples")
        logger.info(f"Modalities: {manifest.get('stats', {})}")
    else:
        logger.warning("No manifest found, will attempt to load available data")
    
    # Create model (using integrated model from src)
    try:
        from src.integrated_model import IntegratedModel
        model = IntegratedModel(
            input_dim=10000,  # Max flattened input
            latent_dim=512,
            num_modalities=6
        )
        logger.info("Created IntegratedModel for omni-modal training")
    except Exception as e:
        logger.warning(f"Could not load IntegratedModel: {e}")
        logger.info("Creating simple fallback model...")
        
        class SimpleModel(nn.Module):
            def __init__(self, input_dim=10000, latent_dim=512):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, 2048),
                    nn.ReLU(),
                    nn.Linear(2048, 512),
                    nn.ReLU(),
                    nn.Linear(512, latent_dim)
                )
                self.decoder = nn.Sequential(
                    nn.Linear(latent_dim, 512),
                    nn.ReLU(),
                    nn.Linear(512, 2048),
                    nn.ReLU(),
                    nn.Linear(2048, input_dim)
                )
            
            def encode(self, x):
                return self.encoder(x)
            
            def decode(self, z):
                return self.decoder(z)
            
            def forward(self, x):
                return self.encode(x)
        
        model = SimpleModel()
    
    # Load existing checkpoint if provided
    if args.model_path and Path(args.model_path).exists():
        logger.info(f"Loading model from {args.model_path}")
        checkpoint = torch.load(args.model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create datasets
    logger.info("Loading omni-modal dataset...")
    full_dataset = OmniModalDataset(
        processed_dir=args.processed_dir,
        max_samples_per_modality=args.max_samples
    )
    
    # Split train/val
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=lambda x: {
            "input": torch.stack([item["input"] for item in x]),
            "modality": [item["modality"] for item in x],
            "metadata": [item["metadata"] for item in x]
        }
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda x: {
            "input": torch.stack([item["input"] for item in x]),
            "modality": [item["modality"] for item in x],
            "metadata": [item["metadata"] for item in x]
        }
    )
    
    # Create trainer
    trainer = OmniModalTrainer(
        model=model,
        train_config={
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "epochs": args.epochs
        }
    )
    
    # Train
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        save_dir=args.checkpoint_dir
    )
    
    # Save training log
    log_file = Path(args.checkpoint_dir) / "training_history.json"
    with open(log_file, 'w') as f:
        json.dump(history, f, indent=2)
    
    logger.info(f"Training history saved to {log_file}")


if __name__ == "__main__":
    main()
