"""
Training Script for ALSRJEPA Model with Real Datasets

This script trains the Integrated ALSRJEPA model using real datasets
downloaded from public sources (Hugging Face, etc.).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
from pathlib import Path
import json
import random

from src.integrated_model import IntegratedALSRJEPA
from src.training import ALSRJEPATrainer, count_parameters


class RealTextDataset(Dataset):
    """Dataset para treinar com textos reais do manifesto."""
    
    def __init__(self, corpus_path: str, latent_dim: int = 512, input_dim: int = 768, max_samples: int = None):
        self.latent_dim = latent_dim
        self.input_dim = input_dim
        
        # Carrega textos do arquivo
        print(f"Carregando corpus de: {corpus_path}")
        self.texts = []
        with open(corpus_path, 'r', encoding='utf-8') as f:
            for line in f:
                text = line.strip()
                if text:
                    self.texts.append(text)
        
        if max_samples:
            self.texts = self.texts[:max_samples]
        
        print(f"  Total de textos carregados: {len(self.texts)}")
        
        # Simula encoding simples (bag-of-words ou TF-IDF simplificado)
        # Na prática, você usaria um tokenizer real
        self.vocab = self._build_vocab()
        
    def _build_vocab(self):
        """Constroi vocabulário simples."""
        vocab = {}
        idx = 0
        for text in self.texts:
            words = text.lower().split()
            for word in words:
                if word not in vocab:
                    vocab[word] = idx
                    idx += 1
        return vocab
    
    def _text_to_vector(self, text: str) -> torch.Tensor:
        """Converte texto em vetor simples (média dos embeddings das palavras)."""
        words = text.lower().split()
        if not words:
            return torch.randn(self.input_dim)
        
        # Cria embedding simples baseado no hash da palavra
        vectors = []
        for word in words[:50]:  # Limite de palavras
            # Hash determinístico para criar embedding
            h = hash(word) % 1000
            vec = torch.randn(self.input_dim) * 0.1 + h * 0.01
            vectors.append(vec)
        
        if vectors:
            return torch.stack(vectors).mean(dim=0)
        return torch.randn(self.input_dim)
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        input_vec = self._text_to_vector(text)
        target = torch.randn(self.latent_dim) * 0.5  # Target sintético para demonstração
        
        return {
            'input': input_vec,
            'modality': 'text',
            'target': target,
            'raw_text': text  # Mantém texto original para debug
        }


def load_manifest(manifest_path: str) -> dict:
    """Carrega o manifesto de dados."""
    with open(manifest_path, 'r') as f:
        return json.load(f)


def create_dataloaders_from_manifest(
    manifest_path: str, 
    batch_size: int = 32, 
    latent_dim: int = 512,
    input_dim: int = 768,
    max_train_samples: int = 800,
    max_val_samples: int = 200
):
    """Cria dataloaders a partir do manifesto."""
    
    manifest = load_manifest(manifest_path)
    
    # Verifica se há dados de texto
    if not manifest.get('text') or len(manifest['text']) == 0:
        print("⚠️ Nenhum dado de texto encontrado no manifesto. Usando dataset sintético.")
        from examples.train_model import SyntheticDataset
        train_dataset = SyntheticDataset(num_samples=max_train_samples, latent_dim=latent_dim, input_dim=input_dim)
        val_dataset = SyntheticDataset(num_samples=max_val_samples, latent_dim=latent_dim, input_dim=input_dim)
    else:
        # Usa primeiro dataset de texto disponível
        text_data = manifest['text'][0]
        corpus_path = text_data['path']
        
        print(f"Usando dataset: {corpus_path}")
        print(f"  Samples disponíveis: {text_data.get('count', 'unknown')}")
        
        # Divide em treino e validação
        total_samples = min(max_train_samples + max_val_samples, text_data.get('count', max_train_samples + max_val_samples))
        
        full_dataset = RealTextDataset(
            corpus_path=corpus_path,
            latent_dim=latent_dim,
            input_dim=input_dim,
            max_samples=total_samples
        )
        
        # Split manual
        train_size = min(max_train_samples, len(full_dataset))
        val_size = min(max_val_samples, len(full_dataset) - train_size)
        
        train_indices = list(range(train_size))
        val_indices = list(range(train_size, train_size + val_size))
        
        train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
        val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    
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


def train_with_real_data(
    num_epochs: int = 10,
    batch_size: int = 16,
    latent_dim: int = 512,
    action_dim: int = 32,
    learning_rate: float = 1e-4,
    checkpoint_dir: str = "checkpoints_real",
    manifest_path: str = "./data/processed/manifest.json",
    max_train_samples: int = 800,
    max_val_samples: int = 200,
):
    """Treina o modelo com dados reais."""
    
    print("=" * 70)
    print("ALSRJEPA Training with Real Datasets")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    print()
    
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
        'num_training_steps': num_epochs * max_train_samples // batch_size,
    }
    
    print("Creating Integrated ALSRJEPA model...")
    model = IntegratedALSRJEPA(config)
    model.to(device)
    
    param_counts = count_parameters(model)
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {param_counts['total']:,}")
    print(f"  Trainable parameters: {param_counts['trainable']:,}")
    print()
    
    print("Loading datasets from manifest...")
    train_loader, val_loader = create_dataloaders_from_manifest(
        manifest_path=manifest_path,
        batch_size=batch_size,
        latent_dim=latent_dim,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples
    )
    
    print(f"  Training samples: {len(train_loader.dataset)}")
    print(f"  Validation samples: {len(val_loader.dataset)}")
    print(f"  Batch size: {batch_size}")
    print()
    
    trainer = ALSRJEPATrainer(
        model=model,
        config=config,
        device=device,
        use_mixed_precision=False,
        gradient_accumulation_steps=1,
        checkpoint_dir=checkpoint_dir,
        log_interval=2,
    )
    
    class ReconstructionLoss(nn.Module):
        def forward(self, outputs: dict, targets: torch.Tensor) -> torch.Tensor:
            if 'final_output' in outputs:
                pred = outputs['final_output']
            elif 'latent_encoding' in outputs:
                pred = outputs['latent_encoding']
            else:
                pred = [v for v in outputs.values() if isinstance(v, torch.Tensor)][0]
            
            if pred.shape != targets.shape:
                if pred.dim() > targets.dim():
                    pred = pred.mean(dim=tuple(range(1, pred.dim() - targets.dim() + 1)))
                elif pred.dim() < targets.dim():
                    pred = pred.unsqueeze(-1).expand_as(targets)
                else:
                    min_dim = min(pred.shape[-1], targets.shape[-1])
                    pred = pred[..., :min_dim]
                    targets = targets[..., :min_dim]
            
            return nn.functional.mse_loss(pred, targets, reduction='mean')
    
    loss_fn = ReconstructionLoss()
    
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
        
        print("\n" + "=" * 70)
        print("Training Completed!")
        print("=" * 70)
        print(f"\nFinal Training Loss: {history['train_loss'][-1]:.4f}")
        if history['val_loss']:
            print(f"Final Validation Loss: {history['val_loss'][-1]:.4f}")
            print(f"Best Validation Loss: {trainer.best_loss:.4f}")
        print(f"\nCheckpoints saved to: {Path(checkpoint_dir).absolute()}")
        
        return model, trainer, history
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        trainer.save_checkpoint("checkpoint_interrupted.pt")
        return model, trainer, trainer.training_history
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train ALSRJEPA with Real Data")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints_real", help="Checkpoint directory")
    parser.add_argument("--manifest", type=str, default="./data/processed/manifest.json", help="Path to manifest")
    parser.add_argument("--max-train", type=int, default=800, help="Max training samples")
    parser.add_argument("--max-val", type=int, default=200, help="Max validation samples")
    
    args = parser.parse_args()
    
    model, trainer, history = train_with_real_data(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        checkpoint_dir=args.checkpoint_dir,
        manifest_path=args.manifest,
        max_train_samples=args.max_train,
        max_val_samples=args.max_val,
    )
    
    print("\n✓ Training with real data completed!")
    print(f"Checkpoints: {Path(args.checkpoint_dir).absolute()}")
