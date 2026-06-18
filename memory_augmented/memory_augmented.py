import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class AttentionMemoryHead(nn.Module):
    """Attention-based memory head for external memory access."""
    
    def __init__(self, key_dim: int, value_dim: int):
        super().__init__()
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.query_proj = nn.Linear(key_dim, key_dim)
        self.key_proj = nn.Linear(key_dim, key_dim)
    
    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Compute attention weights over memory."""
        q = self.query_proj(query)
        k = self.key_proj(memory)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.key_dim ** 0.5)
        weights = F.softmax(scores, dim=-1)
        
        return weights

class ExternalMemoryBank:
    """External memory bank for storing and retrieving information."""
    
    def __init__(self, memory_size: int, key_dim: int, value_dim: int):
        self.memory_size = memory_size
        self.key_dim = key_dim
        self.value_dim = value_dim
        
        self.keys = torch.randn(memory_size, key_dim)
        self.values = torch.randn(memory_size, value_dim)
        self.write_head = 0
    
    def write(self, key: torch.Tensor, value: torch.Tensor):
        """Write key-value pair to memory."""
        # Handle batch dimension - take first item or average
        if key.dim() == 2:
            key = key[0] if key.shape[0] > 1 else key.squeeze(0)
        if value.dim() == 2:
            value = value[0] if value.shape[0] > 1 else value.squeeze(0)
        
        self.keys[self.write_head] = key
        self.values[self.write_head] = value
        self.write_head = (self.write_head + 1) % self.memory_size
    
    def read(self, query: torch.Tensor) -> torch.Tensor:
        """Read from memory using attention."""
        scores = torch.matmul(query, self.keys.transpose(-1, -2))
        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, self.values)
        return output

class MemoryAugmentedNeuralNetwork(nn.Module):
    """Neural network augmented with external memory for continual learning."""
    
    def __init__(self, input_dim: int, hidden_dim: int, memory_size: int = 1000):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.memory_size = memory_size
        
        # Neural components
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.processor = nn.Linear(hidden_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim)
        
        # Memory components
        self.memory = ExternalMemoryBank(memory_size, hidden_dim, hidden_dim)
        self.attention_head = AttentionMemoryHead(hidden_dim, hidden_dim)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with memory interaction."""
        # Encode
        encoded = self.encoder(x)
        
        # Read from memory
        memory_read = self.memory.read(encoded)
        
        # Process with memory
        processed = self.processor(encoded + memory_read)
        
        # Write to memory
        self.memory.write(encoded, processed)
        
        # Decode
        output = self.decoder(processed)
        
        return output, processed