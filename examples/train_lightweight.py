"""
Treinamento Leve do ALSRJEPA com Dados Reais
Otimizado para ambientes com recursos limitados (sem salvar checkpoints).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
from pathlib import Path
import json
import sys
import os

sys.path.insert(0, '/workspace')

from src.integrated_model import IntegratedALSRJEPA


class RealTextDataset(Dataset):
    def __init__(self, corpus_path: str, latent_dim: int = 512, input_dim: int = 768, max_samples: int = None):
        self.latent_dim = latent_dim
        self.input_dim = input_dim
        
        print(f"Carregando corpus: {corpus_path}")
        self.texts = []
        with open(corpus_path, 'r', encoding='utf-8') as f:
            for line in f:
                text = line.strip()
                if text:
                    self.texts.append(text)
        
        if max_samples:
            self.texts = self.texts[:max_samples]
        print(f"  Samples: {len(self.texts)}")
        
    def _text_to_vector(self, text: str) -> torch.Tensor:
        words = text.lower().split()
        if not words:
            return torch.randn(self.input_dim)
        vectors = []
        for word in words[:50]:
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
        target = torch.randn(self.latent_dim) * 0.5
        return {'input': input_vec, 'modality': 'text', 'target': target}


def train_lightweight(epochs: int = 3, batch_size: int = 16, lr: float = 0.0005, max_samples: int = 500):
    print("=" * 60)
    print("ALSRJEPA - Treinamento Leve com Dados Reais")
    print("=" * 60)
    
    device = torch.device('cpu')
    print(f"\nDevice: {device}")
    
    config = {
        'latent_dim': 512, 'action_dim': 32, 'memory_size': 50,
        'num_agents': 2, 'htm_levels': 1, 'liquid_layers': 1,
        'mcts_simulations': 10, 'autogen_enabled': False,
        'learning_rate': lr, 'weight_decay': 0.01, 'optimizer': 'adam',
    }
    
    print("\nCriando modelo...")
    model = IntegratedALSRJEPA(config)
    model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parametros totais: {total_params:,}")
    print(f"  Treinaveis: {trainable_params:,}")
    
    manifest_path = "/workspace/data/processed/manifest.json"
    if os.path.exists(manifest_path):
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        if manifest.get('text'):
            corpus_path = manifest['text'][0]['path']
            dataset = RealTextDataset(corpus_path, max_samples=max_samples)
        else:
            print("Usando dados sinteticos...")
            class SyntheticDataset(Dataset):
                def __init__(self, n=500):
                    self.n = n
                    self.inputs = torch.randn(n, 768)
                    self.targets = torch.randn(n, 512)
                def __len__(self): return self.n
                def __getitem__(self, i):
                    return {'input': self.inputs[i], 'modality': 'text', 'target': self.targets[i]}
            dataset = SyntheticDataset(max_samples)
    else:
        print("Manifesto nao encontrado. Usando dados sinteticos...")
        class SyntheticDataset(Dataset):
            def __init__(self, n=500):
                self.n = n
                self.inputs = torch.randn(n, 768)
                self.targets = torch.randn(n, 512)
            def __len__(self): return self.n
            def __getitem__(self, i):
                return {'input': self.inputs[i], 'modality': 'text', 'target': self.targets[i]}
        dataset = SyntheticDataset(max_samples)
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    print(f"\nDados:")
    print(f"  Treino: {len(train_dataset)} samples")
    print(f"  Validacao: {len(val_dataset)} samples")
    print(f"  Batch size: {batch_size}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    def loss_fn(outputs, targets):
        if 'final_output' in outputs:
            pred = outputs['final_output']
        elif 'latent_encoding' in outputs:
            pred = outputs['latent_encoding']
        else:
            pred = [v for v in outputs.values() if isinstance(v, torch.Tensor)][0]
        if pred.shape != targets.shape:
            min_dim = min(pred.shape[-1], targets.shape[-1])
            pred = pred[..., :min_dim]
            targets = targets[..., :min_dim]
        return nn.functional.mse_loss(pred, targets)
    
    print("\n" + "=" * 60)
    print(f"Iniciando treino: {epochs} epochs")
    print("=" * 60)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        
        for batch in train_loader:
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            modality = batch['modality'][0]
            
            optimizer.zero_grad()
            outputs = model(inputs, modality)
            loss = loss_fn(outputs, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_train_loss = total_loss / max(num_batches, 1)
        
        model.eval()
        val_loss = 0
        val_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch['input'].to(device)
                targets = batch['target'].to(device)
                modality = batch['modality'][0]
                outputs = model(inputs, modality)
                loss = loss_fn(outputs, targets)
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / max(val_batches, 1)
        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
        
        print(f"Epoch {epoch+1}/{epochs} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} {'*' if is_best else ''}")
    
    print("\n" + "=" * 60)
    print("Treinamento Concluido!")
    print("=" * 60)
    print(f"\nMelhor loss de validacao: {best_val_loss:.4f}")
    print("\nNota: Checkpoints nao foram salvos para economizar disco.")
    
    return model, best_val_loss


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3, help="Numero de epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0005, help="Learning rate")
    parser.add_argument("--samples", type=int, default=500, help="Max samples")
    
    args = parser.parse_args()
    
    model, best_loss = train_lightweight(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_samples=args.samples
    )
    
    print("\n Script concluido com sucesso!")
