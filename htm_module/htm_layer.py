import torch
import torch.nn as nn
from collections import deque

class HTMLayer(nn.Module):
    """Hierarchical Temporal Memory layer for temporal sequence processing."""
    
    def __init__(self, input_size: int, hidden_size: int | None = None, max_sequence_length: int = 100):
        super().__init__()
        self.input_size = input_size
        # default hidden size equals input size if not provided
        self.hidden_size = hidden_size if hidden_size is not None else input_size
        self.max_sequence_length = max_sequence_length
        
        # Temporal pooler
        self.temporal_pooler = nn.Linear(input_size, self.hidden_size)
        
        # Sequence memory
        self.sequence_memory = deque(maxlen=max_sequence_length)
        
        # Predictive cell
        self.predictor = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process input through HTM layer."""
        # Temporal pooling
        pooled = self.temporal_pooler(x)
        
        # Store in sequence memory
        self.sequence_memory.append(pooled.detach().cpu().numpy())
        
        # Prediction
        prediction = self.predictor(pooled)
        
        return prediction
    
    def get_sequence_context(self) -> torch.Tensor:
        """Get context from sequence memory."""
        if len(self.sequence_memory) == 0:
            return torch.zeros(self.hidden_size)
        
        # Average recent history
        context = torch.tensor([list(self.sequence_memory)]).mean(dim=1)
        return torch.from_numpy(context).float()

class TemporalMemoryModel(nn.Module):
    """Multi-level HTM for hierarchical temporal understanding."""
    
    def __init__(self, input_size: int, levels: int = 3):
        super().__init__()
        self.levels = levels
        # Use input_size/latent_dim as the hidden size for subsequent levels to remain consistent
        self.htm_layers = nn.ModuleList([
            HTMLayer(input_size if i == 0 else input_size, hidden_size=input_size)
            for i in range(levels)
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process through hierarchical levels."""
        current = x
        for layer in self.htm_layers:
            current = layer(current)
        return current
    
    def get_temporal_prediction(self) -> torch.Tensor:
        """Get prediction from temporal memory."""
        predictions = []
        for layer in self.htm_layers:
            predictions.append(layer.get_sequence_context())
        return torch.stack(predictions).mean(dim=0)