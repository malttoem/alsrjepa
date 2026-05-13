import torch
import torch.nn as nn
from typing import Dict

class LiquidTimeConstantCell(nn.Module):
    """Liquid Time Constant cell for adaptive processing."""
    
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Input-to-hidden
        self.w_in = nn.Linear(input_size, hidden_size)
        
        # Recurrent connections
        self.w_rec = nn.Linear(hidden_size, hidden_size)
        
        # Time constant modulation (adaptive)
        self.tau_module = nn.Sequential(
            nn.Linear(hidden_size + input_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, hidden_size),
            nn.Softplus()  # Ensure positive time constants
        )
    
    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Liquid time constant cell forward."""
        # Compute input and recurrent signals
        input_signal = self.w_in(x)
        rec_signal = self.w_rec(h)
        
        # Compute adaptive time constants
        tau = self.tau_module(torch.cat([h, x], dim=-1))
        
        # Update hidden state with adaptive time constant
        dh_dt = -h / tau + torch.tanh(input_signal + rec_signal)
        h_new = h + dh_dt
        
        return h_new

class LiquidNeuralNetwork(nn.Module):
    """Liquid Neural Network for continuous adaptive processing."""
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int, num_layers: int = 2):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        
        # Create layers
        self.cells = nn.ModuleList([
            LiquidTimeConstantCell(input_size if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)
        ])
        
        # Output layer
        self.output_layer = nn.Linear(hidden_size, output_size)
    
    def forward(self, x: torch.Tensor, hidden_states=None) -> torch.Tensor:
        """Forward pass through liquid layers."""
        if hidden_states is None:
            hidden_states = [torch.zeros(x.shape[0], self.hidden_size) for _ in range(self.num_layers)]
        
        current_input = x
        new_hidden_states = []
        
        for i, cell in enumerate(self.cells):
            hidden_states[i] = cell(current_input, hidden_states[i])
            new_hidden_states.append(hidden_states[i])
            current_input = hidden_states[i]
        
        # Output from final hidden state
        output = self.output_layer(current_input)
        
        return output
    
    def get_state_dict(self) -> Dict[str, torch.Tensor]:
        """Get readable state representation."""
        return {
            'weights': self.state_dict(),
            'config': {
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'output_size': self.output_size,
                'num_layers': self.num_layers
            }
        }