"""
Pytest configuration and fixtures for ALSRJEPA tests.
"""

import pytest
import torch
import numpy as np
from typing import Dict, Any


@pytest.fixture
def sample_tensor():
    """Provide a sample tensor for testing."""
    return torch.randn(2, 512)


@pytest.fixture
def batch_tensor():
    """Provide a batch of tensors."""
    return torch.randn(4, 512)


@pytest.fixture
def image_tensor():
    """Provide sample image tensor (batch_size=2, channels=3, height=224, width=224)."""
    return torch.randn(2, 3, 224, 224)


@pytest.fixture
def audio_tensor():
    """Provide sample audio spectrogram tensor."""
    return torch.randn(2, 128, 100)


@pytest.fixture
def text_input():
    """Provide sample text input."""
    return "This is a sample text for testing the model."


@pytest.fixture
def config_dict() -> Dict[str, Any]:
    """Provide basic configuration dictionary."""
    return {
        'latent_dim': 512,
        'action_dim': 32,
        'memory_size': 200,
        'num_agents': 2,
        'htm_levels': 2,
        'liquid_layers': 1,
        'mcts_simulations': 5,
        'use_pretrained_encoders': False,
        'autogen_enabled': False
    }


@pytest.fixture
def production_config() -> Dict[str, Any]:
    """Provide production-ready configuration."""
    return {
        'latent_dim': 512,
        'action_dim': 32,
        'memory_size': 200,
        'num_agents': 3,
        'htm_levels': 3,
        'liquid_layers': 2,
        'mcts_simulations': 50,
        'use_pretrained_encoders': False,
        'autogen_enabled': False,
        'mixed_precision': True,
        'gradient_accumulation_steps': 2
    }


@pytest.fixture(autouse=True)
def cleanup_cuda():
    """Clean up CUDA memory after each test."""
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "slow: mark test as slow"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as integration test"
    )
    config.addinivalue_line(
        "markers", "unit: mark test as unit test"
    )
