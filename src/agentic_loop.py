import torch
import torch.nn as nn
from .latent_dynamics import LatentWorldModel

class AgenticReasoningLoop:
    """
    Substitui a recursão perigosa por um loop iterativo robusto.
    O agente raciocina, planeja ações com o World Model e executa até convergir.
    Implementa um grafo de estado implícito para gerenciamento seguro do raciocínio.
    """
    def __init__(self, world_model: LatentWorldModel, max_iterations=10, convergence_threshold=0.05):
        self.world_model = world_model
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold

    def think_and_act(self, initial_state: torch.Tensor, policy_network: nn.Module) -> dict:
        """
        Loop principal de raciocínio latente.
        Executa iterações de pensamento até convergência ou limite máximo.
        
        Args:
            initial_state: Tensor inicial do espaço latente (embedding JEPA)
            policy_network: Rede neural que gera ações baseadas no estado
            
        Returns:
            dict com estado final, melhor ação, histórico de raciocínio e status de convergência
        """
        current_state = initial_state.clone()
        history = []
        converged = False
        
        for iteration in range(self.max_iterations):
            # 1. Gera uma ação candidata baseada no estado atual (Política)
            action = policy_network(current_state)
            
            # 2. Simula o futuro no espaço latente (Rollout do World Model)
            # O agente "imagina" o que acontece se executar essa ação
            next_state_pred, expected_reward, uncertainty = self.world_model.step(current_state, action)
            
            # 3. Atualiza o estado interno baseado na predição (Raciocínio)
            # Mistura o estado atual com a predição futura (suavização exponencial)
            current_state = 0.7 * current_state + 0.3 * next_state_pred.detach()
            
            # Log da iteração
            iteration_data = {
                'iteration': iteration,
                'action_norm': action.norm().item(),
                'expected_reward': expected_reward.item() if hasattr(expected_reward, 'item') else float(expected_reward),
                'uncertainty': torch.norm(uncertainty).item(),
                'state_delta': torch.norm(next_state_pred - initial_state).item()
            }
            history.append(iteration_data)
            
            # 4. Verifica Convergência (Active Inference)
            # Se a incerteza é baixa e a recompensa é estável, o agente para de pensar
            delta_state = torch.norm(next_state_pred - initial_state).item()
            
            # Critérios de convergência:
            # - Delta de estado pequeno (estabilidade)
            # - Recompensa esperada positiva (viabilidade)
            reward_val = expected_reward.item() if hasattr(expected_reward, 'item') else float(expected_reward)
            if delta_state < self.convergence_threshold and reward_val > 0:
                converged = True
                break
                
        return {
            'final_state': current_state,
            'best_action': action,
            'reasoning_history': history,
            'converged': converged,
            'iterations_used': len(history),
            'final_uncertainty': history[-1]['uncertainty'] if history else 0.0,
            'final_reward': history[-1]['expected_reward'] if history else 0.0
        }
