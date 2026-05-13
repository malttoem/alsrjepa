import torch
import torch.nn as nn
from typing import List, Dict, Callable

class SymbolicReasoner:
    """Symbolic reasoning component integrated with neural processing."""
    
    def __init__(self, knowledge_base: Dict[str, str]):
        self.knowledge_base = knowledge_base
        self.rules = []
    
    def add_rule(self, premise: str, conclusion: str):
        """Add a symbolic rule."""
        self.rules.append((premise, conclusion))
    
    def infer(self, fact: str) -> List[str]:
        """Perform symbolic inference."""
        inferred = [fact]
        for premise, conclusion in self.rules:
            if premise in inferred:
                inferred.append(conclusion)
        return inferred

class NeuroSymbolicModel(nn.Module):
    """Hybrid neural-symbolic model for reasoning."""
    
    def __init__(self, latent_dim: int = 512, symbolic_reasoner: SymbolicReasoner = None):
        super().__init__()
        self.latent_dim = latent_dim
        self.symbolic_reasoner = symbolic_reasoner or SymbolicReasoner({})
        
        # Neural encoder
        self.neural_encoder = nn.Linear(latent_dim, latent_dim)
        
        # Attention mechanism for symbol grounding
        self.attention = nn.MultiheadAttention(latent_dim, num_heads=8)
        
        # Symbolic-neural bridge
        self.bridge = nn.Linear(latent_dim, latent_dim)
    
    def forward(self, latent: torch.Tensor, symbolic_facts: List[str] = None) -> torch.Tensor:
        """Integrate neural and symbolic processing."""
        neural_repr = self.neural_encoder(latent)
        
        if symbolic_facts:
            # Perform symbolic reasoning
            inferred_facts = []
            for fact in symbolic_facts:
                inferred_facts.extend(self.symbolic_reasoner.infer(fact))
            
            # Attention-based grounding
            combined = neural_repr
            if len(inferred_facts) > 0:
                combined, _ = self.attention(neural_repr.unsqueeze(0), neural_repr.unsqueeze(0), neural_repr.unsqueeze(0))
                combined = combined.squeeze(0)
        else:
            combined = neural_repr
        
        result = self.bridge(combined)
        return result
    
    def explain_decision(self, latent: torch.Tensor, symbolic_facts: List[str]) -> str:
        """Generate explanation for decision."""
        explanations = []
        for fact in symbolic_facts:
            inferred = self.symbolic_reasoner.infer(fact)
            explanations.append(f"Facts: {fact} -> Inferred: {inferred}")
        return " | ".join(explanations)