import torch
import torch.nn as nn
import torch.nn.functional as F

class LatentWorldModel(nn.Module):
    """
    Modelo de Mundo que opera no espaço latente.
    Recebe o estado atual (S_t) e uma ação (A_t) e prevê o próximo estado (S_{t+1}).
    Inspirado no DreamerV3 - RSSM (Recurrent State Space Model).
    """
    def __init__(self, state_dim=512, action_dim=32, hidden_dim=512):
        super().__init__()
        # Modelo de Transição (Determinístico + Estocástico)
        self.transition_mlp = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, state_dim)
        )
        
        # Modelo de Recompensa/Valor (Avalia se o estado é bom)
        self.reward_head = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1)
        )
        
        # Modelo de Incerteza (Para Active Inference - Curiosidade)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, state_dim)
        )

    def step(self, state, action):
        """Simula um passo no futuro puramente no espaço vetorial (sem renderizar pixels)."""
        if action.dim() == 1: action = action.unsqueeze(0)
        if state.dim() == 1: state = state.unsqueeze(0)
            
        # Predição do próximo estado latente
        next_state = self.transition_mlp(torch.cat([state, action], dim=-1))
        
        # Avaliação do estado
        expected_reward = self.reward_head(next_state)
        uncertainty = self.uncertainty_head(next_state) # Variância latente
        
        return next_state, expected_reward, uncertainty

    def rollout(self, initial_state, action_sequence):
        """
        Executa uma sequência de ações no espaço latente (usado pelo MCTS).
        Retorna a recompensa total e a incerteza acumulada.
        """
        current_state = initial_state
        total_reward = 0.0
        total_uncertainty = 0.0
        
        for action in action_sequence:
            current_state, reward, uncertainty = self.step(current_state, action)
            total_reward += reward.item()
            total_uncertainty += torch.norm(uncertainty).item()
            
        return total_reward, total_uncertainty
