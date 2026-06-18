import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any, List
import math
import warnings


class RecursiveAgent(nn.Module):
    """Production-ready recursive agent with proper action generation."""
    
    def __init__(self, input_dim: int = 512, hidden_dim: int = 512, max_recursion: int = 5):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.max_recursion = max_recursion
        
        # Reasoning layers with residual connections
        self.reasoning_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # Policy network for action generation (replaces placeholder)
        self.policy_network = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
            nn.Tanh()  # Bound actions to [-1, 1]
        )
        
        # Value estimation for convergence checking
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Convergence monitor
        self.convergence_threshold = 0.01
        self.min_improvement = 0.001
    
    def forward(self, latent_input: torch.Tensor, recursion_level: int = 0, 
                prev_value: Optional[float] = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Forward pass with proper action generation and convergence monitoring.
        
        Args:
            latent_input: Input latent tensor
            recursion_level: Current recursion depth
            prev_value: Previous value estimate for convergence check
        
        Returns:
            Tuple of (output_tensor, metadata_dict)
        """
        metadata = {
            'recursion_level': recursion_level,
            'converged': False,
            'value': None,
            'improvement': None
        }
        
        if recursion_level >= self.max_recursion:
            metadata['converged'] = True
            metadata['reason'] = 'max_recursion_reached'
            return latent_input, metadata
        
        # Reasoning step
        reasoned = self.reasoning_layer(latent_input)
        
        # Generate meaningful action (not random!)
        action_result = self.policy_network(reasoned)
        
        # Residual connection
        output = latent_input + action_result
        
        # Value estimation for convergence
        current_value = self.value_head(reasoned).mean().item()
        metadata['value'] = current_value
        
        # Check convergence
        if prev_value is not None:
            improvement = abs(current_value - prev_value)
            metadata['improvement'] = improvement
            
            if improvement < self.min_improvement:
                metadata['converged'] = True
                metadata['reason'] = 'value_converged'
                return output, metadata
        
        # Recursive call if not converged
        if not metadata['converged']:
            next_output, next_metadata = self.forward(
                output, 
                recursion_level + 1, 
                current_value
            )
            metadata.update({
                'final_recursion': next_metadata['recursion_level'],
                'final_value': next_metadata.get('value')
            })
            return next_output, metadata
        
        return output, metadata


class MultiAgentSystem(nn.Module):
    """Multi-agent system with proper aggregation and attention."""
    
    def __init__(self, num_agents: int = 3, input_dim: int = 512, hidden_dim: int = 512):
        super().__init__()
        self.num_agents = num_agents
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Create specialized agents
        self.agents = nn.ModuleList([
            RecursiveAgent(input_dim, hidden_dim, max_recursion=5) 
            for _ in range(num_agents)
        ])
        
        # Attention-based aggregation (better than simple mean)
        self.attention_query = nn.Parameter(torch.randn(1, hidden_dim))
        self.attention_key = nn.Linear(hidden_dim, hidden_dim)
        self.attention_value = nn.Linear(hidden_dim, hidden_dim)
        
        # Final fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, input_data: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Process input through all agents with attention-based aggregation.
        
        Args:
            input_data: Input tensor [batch, dim]
        
        Returns:
            Tuple of (aggregated_output, metadata)
        """
        batch_size = input_data.shape[0]
        
        # Process through each agent
        agent_outputs = []
        agent_values = []
        metadata = {'agents': []}
        
        for i, agent in enumerate(self.agents):
            output, agent_meta = agent(input_data)
            agent_outputs.append(output)
            agent_values.append(agent_meta.get('value', 0.0))
            
            metadata['agents'].append({
                'id': i,
                'recursion_depth': agent_meta.get('final_recursion', agent_meta['recursion_level']),
                'value': agent_meta.get('value'),
                'converged': agent_meta.get('converged', False)
            })
        
        # Stack outputs [num_agents, batch, dim]
        stacked = torch.stack(agent_outputs)
        
        # Attention-based aggregation
        query = self.attention_query.expand(batch_size, -1, -1)  # [batch, 1, dim]
        keys = self.attention_key(stacked.transpose(0, 1))  # [batch, num_agents, dim]
        values = self.attention_value(stacked.transpose(0, 1))
        
        # Compute attention weights
        attention_scores = torch.matmul(query, keys.transpose(-1, -2)) / math.sqrt(self.hidden_dim)
        attention_weights = F.softmax(attention_scores, dim=-1)  # [batch, 1, num_agents]
        
        # Weighted sum
        attended = torch.matmul(attention_weights, values).squeeze(1)  # [batch, dim]
        
        # Concatenate with mean and fuse
        mean_output = stacked.mean(dim=0)
        combined = torch.cat([attended, mean_output], dim=-1)
        final_output = self.fusion_layer(combined)
        
        metadata['aggregation'] = {
            'method': 'attention',
            'agent_values': agent_values,
            'best_agent': int(torch.argmax(torch.tensor(agent_values)).item())
        }
        
        return final_output, metadata
    
    def get_agent_diversity(self) -> float:
        """Measure diversity among agents based on their reasoning layers."""
        weights = []
        for agent in self.agents:
            weights.append(agent.reasoning_layer[0].weight.flatten())
        
        stacked = torch.stack(weights)
        mean = stacked.mean(dim=0, keepdim=True)
        variance = ((stacked - mean) ** 2).mean().item()
        
        return variance