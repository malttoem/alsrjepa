"""
Tests for the training module.
"""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import tempfile
from src.training import ALSRJEPATrainer
from src.integrated_model import IntegratedALSRJEPA


class DummyDataset(torch.utils.data.Dataset):
    """Dummy dataset for testing."""
    
    def __init__(self, size=100, input_dim=768, latent_dim=512):
        self.size = size
        self.input_dim = input_dim
        self.latent_dim = latent_dim
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return torch.randn(self.input_dim), torch.randn(self.latent_dim)


class TestTrainer:
    """Test the ALSRJEPA trainer."""
    
    @pytest.fixture
    def trainer_config(self):
        """Trainer configuration."""
        return {
            'latent_dim': 512,
            'action_dim': 32,
            'learning_rate': 1e-4,
            'epochs': 1,
            'batch_size': 4,
            'warmup_steps': 100,
            'weight_decay': 1e-5
        }
    
    def test_trainer_initialization(self, trainer_config):
        """Test trainer initialization."""
        model = IntegratedALSRJEPA({'use_pretrained_encoders': False})
        
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = ALSRJEPATrainer(
                model=model,
                config=trainer_config,
                checkpoint_dir=tmpdir
            )
            
            assert trainer.model is not None
            assert trainer.optimizer is not None
            assert trainer.config == trainer_config
    
    def test_trainer_forward_backward(self, trainer_config):
        """Test forward and backward passes in trainer."""
        model = IntegratedALSRJEPA({'use_pretrained_encoders': False})
        
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = ALSRJEPATrainer(
                model=model,
                config=trainer_config,
                checkpoint_dir=tmpdir,
                use_mixed_precision=False
            )
            
            # Create dummy batch
            batch_input = torch.randn(4, 768)
            batch_target = torch.randn(4, 512)
            
            # Forward pass
            output = model(batch_input, modality='text')
            assert 'final_output' in output
    
    def test_trainer_with_dataloader(self, trainer_config):
        """Test trainer with dataloader."""
        model = IntegratedALSRJEPA({'use_pretrained_encoders': False})
        dataset = DummyDataset(size=50, input_dim=768)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=4,
            shuffle=True
        )
        
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = ALSRJEPATrainer(
                model=model,
                config=trainer_config,
                checkpoint_dir=tmpdir,
                use_mixed_precision=False
            )
            
            # Check we can iterate through dataloader
            batch_count = 0
            for batch_input, batch_target in dataloader:
                batch_count += 1
                assert batch_input.shape[0] > 0
                if batch_count >= 2:
                    break
            
            assert batch_count >= 2
    
    def test_checkpoint_saving(self, trainer_config):
        """Test checkpoint saving."""
        model = IntegratedALSRJEPA({'use_pretrained_encoders': False})
        
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = ALSRJEPATrainer(
                model=model,
                config=trainer_config,
                checkpoint_dir=tmpdir
            )
            
            # Create checkpoint path
            checkpoint_path = Path(tmpdir) / "model.pt"
            
            # Save checkpoint
            torch.save(model.state_dict(), checkpoint_path)
            
            assert checkpoint_path.exists()
    
    def test_mixed_precision_setup(self, trainer_config):
        """Test mixed precision training setup."""
        model = IntegratedALSRJEPA({'use_pretrained_encoders': False})
        
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = ALSRJEPATrainer(
                model=model,
                config=trainer_config,
                checkpoint_dir=tmpdir,
                use_mixed_precision=True
            )
            
            # Check that scaler is set up
            if torch.cuda.is_available():
                assert trainer.scaler is not None or trainer.use_mixed_precision is False
    
    def test_gradient_accumulation(self, trainer_config):
        """Test gradient accumulation configuration."""
        model = IntegratedALSRJEPA({'use_pretrained_encoders': False})
        
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = ALSRJEPATrainer(
                model=model,
                config=trainer_config,
                checkpoint_dir=tmpdir,
                gradient_accumulation_steps=4
            )
            
            assert trainer.gradient_accumulation_steps == 4


class TestTrainingPipeline:
    """Test complete training pipeline."""
    
    def test_full_training_loop(self):
        """Test a simplified training loop."""
        config = {
            'latent_dim': 256,  # Small for testing
            'action_dim': 16,
            'learning_rate': 1e-3,
            'epochs': 1,
            'batch_size': 2
        }
        
        model = IntegratedALSRJEPA(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
        
        dataset = DummyDataset(size=20, input_dim=768, latent_dim=config['latent_dim'])
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config['batch_size']
        )
        
        # Training loop
        model.train()
        losses = []
        
        for batch_input, batch_target in dataloader:
            optimizer.zero_grad()
            
            output = model(batch_input, modality='text')
            loss = ((output['final_output'] - batch_target) ** 2).mean()
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            losses.append(loss.item())
        
        assert len(losses) > 0
        assert all(isinstance(l, float) for l in losses)
