import torch
import torch.nn as nn
from typing import Tuple

class DiffusionSchedule:
    """Diffusion schedule for noise levels."""
    
    def __init__(self, num_timesteps: int = 1000):
        self.num_timesteps = num_timesteps
        self.betas = torch.linspace(0.0001, 0.02, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
    
    def get_noise_level(self, t: int) -> float:
        """Get noise level at timestep t."""
        return self.betas[t].item()
    
    def add_noise(self, x: torch.Tensor, t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add noise to samples."""
        noise = torch.randn_like(x)
        sqrt_alpha = self.alpha_cumprod[t] ** 0.5
        sqrt_one_minus_alpha = (1 - self.alpha_cumprod[t]) ** 0.5
        noisy = sqrt_alpha * x + sqrt_one_minus_alpha * noise
        return noisy, noise

class DiffusionModel(nn.Module):
    """Diffusion model for generation in latent space."""
    
    def __init__(self, latent_dim: int = 512, timesteps: int = 1000):
        super().__init__()
        self.latent_dim = latent_dim
        self.timesteps = timesteps
        self.schedule = DiffusionSchedule(timesteps)
        
        # Noise predictor network
        self.noise_predictor = nn.Sequential(
            nn.Linear(latent_dim + 64, 512),  # +64 for time embedding
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim)
        )
        
        # Time embedding
        self.time_embedding = nn.Embedding(timesteps, 64)
    
    def forward(self, x: torch.Tensor, t: int) -> torch.Tensor:
        """Predict noise in diffusion process."""
        noisy, target_noise = self.schedule.add_noise(x, t)
        
        # Embed time
        t_emb = self.time_embedding(torch.tensor(t))
        
        # Concatenate with noisy input
        combined = torch.cat([noisy, t_emb.repeat(noisy.shape[0], 1)], dim=-1)
        
        # Predict noise
        predicted_noise = self.noise_predictor(combined)
        
        return predicted_noise
    
    def generate(self, shape: Tuple[int, ...], num_steps: int = 50) -> torch.Tensor:
        """Generate samples through reverse diffusion."""
        x = torch.randn(shape)
        
        for t in range(self.timesteps - 1, -1, -num_steps):
            with torch.no_grad():
                predicted_noise = self.forward(x, min(t, self.timesteps - 1))
                # Reverse step
                alpha = self.schedule.alphas[t]
                beta = self.schedule.betas[t]
                x = (x - (beta / (1 - alpha) ** 0.5) * predicted_noise) / (alpha ** 0.5)
                
                if t > 0:
                    x = x + (beta ** 0.5) * torch.randn_like(x)
        
        return x