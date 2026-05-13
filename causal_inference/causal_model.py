import torch
import torch.nn as nn
from typing import Dict, List, Tuple

class CausalGraph:
    """Representation of causal relationships."""
    
    def __init__(self):
        self.edges = {}  # {cause: [effects]}
        self.interventions = []
    
    def add_causal_link(self, cause: str, effect: str):
        """Add causal relationship."""
        if cause not in self.edges:
            self.edges[cause] = []
        self.edges[cause].append(effect)
    
    def add_intervention(self, variable: str, value: torch.Tensor):
        """Record intervention on variable."""
        self.interventions.append((variable, value))
    
    def get_affected_variables(self, variable: str) -> List[str]:
        """Get all variables affected by intervention on variable."""
        affected = set()
        
        def traverse(var):
            if var in self.edges:
                for effect in self.edges[var]:
                    affected.add(effect)
                    traverse(effect)
        
        traverse(variable)
        return list(affected)

class CausalInferenceModel(nn.Module):
    """Model for causal reasoning and counterfactual analysis."""
    
    def __init__(self, latent_dim: int = 512):
        super().__init__()
        self.latent_dim = latent_dim
        self.causal_graph = CausalGraph()
        
        # Causal effect predictor
        self.effect_predictor = nn.Sequential(
            nn.Linear(latent_dim * 2, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim)
        )
        
        # Counterfactual reasoner
        self.counterfactual_reasoner = nn.Sequential(
            nn.Linear(latent_dim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim)
        )
    
    def forward(self, latent: torch.Tensor, intervention: str = None) -> torch.Tensor:
        """Forward with potential causal intervention."""
        if intervention:
            affected = self.causal_graph.get_affected_variables(intervention)
            # Predict effects of intervention
            intervention_repr = torch.randn(latent.shape[0], self.latent_dim)
            combined = torch.cat([latent, intervention_repr], dim=-1)
            output = self.effect_predictor(combined)
        else:
            output = latent
        
        return output
    
    def counterfactual_reasoning(self, observed: torch.Tensor, intervention: torch.Tensor) -> torch.Tensor:
        """Reason about counterfactual scenarios."""
        combined = torch.cat([observed, intervention], dim=-1)
        counterfactual = self.counterfactual_reasoner(combined)
        return counterfactual
    
    def validate_causal_path(self, source: str, target: str, path: List[str]) -> bool:
        """Validate causal path exists in graph."""
        current = source
        for step in path:
            if current not in self.causal_graph.edges or step not in self.causal_graph.edges[current]:
                return False
            current = step
        return current == target