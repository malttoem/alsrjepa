import pytest
from src.main import OmniModalJEPA

def test_model_creation():
    model = OmniModalJEPA()
    assert model is not None

def test_forward_pass():
    model = OmniModalJEPA()
    x = torch.randn(1, 768)
    output = model(x)
    assert output.shape == (1, 512)