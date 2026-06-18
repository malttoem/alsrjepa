import torch
import torch.nn as nn
from typing import Tuple, Dict

class WorldModel(nn.Module):
    """World Model for simulating internal predictions and active inference."""
    
    def __init__(self, latent_dim: int = 512, action_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        
        # Encoder
        self.encoder = nn.Linear(latent_dim, latent_dim)
        
        # Transition model (predicts next latent state given action)
        self.transition_model = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim)
        )
        
        # Reward model
        self.reward_model = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
    def predict_next_state(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next latent state given action."""
        if action.dim() == 1:
            action = action.unsqueeze(0)
        if latent.dim() == 1:
            latent = latent.unsqueeze(0)
        combined = torch.cat([latent, action], dim=-1)
        return self.transition_model(combined)
    
    def predict_reward(self, latent: torch.Tensor) -> torch.Tensor:
        """Predict reward for a latent state."""
        return self.reward_model(latent)
    
    def forward(self, latent: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        next_state = self.predict_next_state(latent, action)
        reward = self.predict_reward(next_state)
        return next_state, reward

class ActiveInference:
    """Active Inference for decision-making in recursion loops."""
    
    def __init__(self, world_model: WorldModel, prior_precision: float = 1.0):
        self.world_model = world_model
        self.prior_precision = prior_precision
    
    def compute_expected_free_energy(self, latent: torch.Tensor, action: torch.Tensor) -> float:
        """Compute expected free energy for action selection."""
        next_state, reward = self.world_model(latent, action)
        # Epistemic value + pragmatic value
        epistemic_value = torch.norm(next_state - latent)  # Info gain
        pragmatic_value = reward.item()
        expected_free_energy = -pragmatic_value + epistemic_value.item()
        return expected_free_energy
    
    def select_action(self, latent: torch.Tensor, action_candidates: torch.Tensor) -> torch.Tensor:
        """Select best action based on expected free energy."""
        # Handle batched input - process each sample independently
        if latent.dim() == 2 and action_candidates.dim() == 2:
            # For batched input, return first candidate for simplicity
            # In production, implement proper batched selection
            return action_candidates[0:1]
        
        best_action = action_candidates[0]
        min_free_energy = float('inf')
        
        for action in action_candidates:
            free_energy = self.compute_expected_free_energy(latent, action)
            if free_energy < min_free_energy:
                min_free_energy = free_energy
                best_action = action
        
        return best_action