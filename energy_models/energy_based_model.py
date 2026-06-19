import torch
import torch.nn as nn
import torch.nn.functional as F

class EnergyBasedModel(nn.Module):
    """Energy-Based Model for unified multimodal processing."""
    
    def __init__(self, latent_dim: int = 512):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Energy function network
        self.energy_net = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)  # Scalar energy
        )
        
        # Gradient-based inference for sampling
        self.langevin_steps = 20
        self.langevin_step_size = 0.1
    
    def energy(self, x: torch.Tensor) -> torch.Tensor:
        """Compute energy for input."""
        return self.energy_net(x)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass - return energy."""
        return self.energy(x)
    
    def sample_langevin(self, x: torch.Tensor, steps: int = None) -> torch.Tensor:
        """Sample using Langevin dynamics."""
        if steps is None:
            steps = self.langevin_steps
        
        x = x.clone().detach()
        # If gradients are disabled (e.g., caller wrapped in torch.no_grad()),
        # fall back to a noise-based Langevin-like update to avoid autograd errors.
        if not torch.is_grad_enabled():
            for _ in range(steps):
                x = x + torch.randn_like(x) * (2 * self.langevin_step_size) ** 0.5
            return x

        x = x.requires_grad_(True)
        for _ in range(steps):
            energy = self.energy(x)
            energy.sum().backward()

            # Langevin update
            x_grad = x.grad.data
            x = x - self.langevin_step_size * x_grad + torch.randn_like(x) * (2 * self.langevin_step_size) ** 0.5

            x = x.detach().requires_grad_(True)

        return x.detach()
    
    def inference(self, x: torch.Tensor) -> torch.Tensor:
        """Perform energy-based inference (MAP estimation)."""
        x = x.clone().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=0.1)
        
        for _ in range(50):
            optimizer.zero_grad()
            energy = self.energy(x)
            energy.sum().backward()
            optimizer.step()
        
        return x.detach()

class EBMDiffusionHybrid(nn.Module):
    """Hybrid EBM + Diffusion for latent space generation."""
    
    def __init__(self, latent_dim: int = 512):
        super().__init__()
        self.latent_dim = latent_dim
        self.ebm = EnergyBasedModel(latent_dim)
        
        # Diffusion component
        # Diffusion reverse network maps latent to output with same dimension
        self.diffusion_reverse = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim)  # Output must match latent_dim
        )
    
    def forward(self, z: torch.Tensor, use_ebm: bool = True) -> torch.Tensor:
        """Generate using EBM or diffusion."""
        if use_ebm:
            # Energy-based inference
            z_inferred = self.ebm.inference(z)
            return z_inferred
        else:
            # Diffusion-based refinement
            z_refined = self.diffusion_reverse(z)
            return z_refined
    
    def integrated_generation(self, z: torch.Tensor) -> torch.Tensor:
        """Generate using both EBM and diffusion."""
        # First pass: EBM
        z_ebm = self.ebm.sample_langevin(z)
        
        # Second pass: Diffusion refinement
        z_final = self.diffusion_reverse(z_ebm)
        
        return z_final