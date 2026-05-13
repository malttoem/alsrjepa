import torch
import numpy as np
from typing import Dict, List, Tuple
import math

class MCTSNode:
    """Node in Monte Carlo Tree Search."""
    
    def __init__(self, state: torch.Tensor, parent=None):
        self.state = state
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value = 0.0
        self.action = None
    
    def ucb(self, c: float = 1.0) -> float:
        """Upper Confidence Bound for node selection."""
        if self.visits == 0:
            return float('inf')
        return self.value / self.visits + c * math.sqrt(math.log(self.parent.visits) / self.visits)
    
    def backpropagate(self, reward: float):
        """Backpropagate reward through tree."""
        self.visits += 1
        self.value += reward
        if self.parent:
            self.parent.backpropagate(reward)

class MCTSPlanner:
    """Monte Carlo Tree Search for planning in latent space."""
    
    def __init__(self, world_model, num_simulations: int = 100, depth: int = 10):
        self.world_model = world_model
        self.num_simulations = num_simulations
        self.depth = depth
        self.root = None
    
    def plan(self, initial_state: torch.Tensor, num_actions: int = 32) -> torch.Tensor:
        """Plan sequence of actions."""
        self.root = MCTSNode(initial_state)
        
        for _ in range(self.num_simulations):
            self._simulate(self.root, depth=0, num_actions=num_actions)
        
        # Select best action
        best_child = max(self.root.children, key=lambda x: x.visits)
        return best_child.action
    
    def _simulate(self, node: MCTSNode, depth: int, num_actions: int):
        """Single MCTS simulation."""
        if depth >= self.depth:
            return 0.0
        
        # Expand node if not fully expanded
        if len(node.children) == 0:
            for i in range(min(num_actions, 4)):  # Limit branching factor
                action = torch.randn(1, 32)  # Placeholder action
                child = MCTSNode(node.state, parent=node)
                child.action = action
                node.children.append(child)
        
        # Select child with highest UCB
        selected_child = max(node.children, key=lambda x: x.ucb())
        
        # Simulate
        next_state, reward = self.world_model(selected_child.state, selected_child.action)
        
        # Recursive simulation
        total_reward = reward.item() + 0.99 * self._simulate(selected_child, depth + 1, num_actions)
        
        # Backpropagate
        selected_child.backpropagate(total_reward)
        
        return total_reward
    
    def get_plan(self) -> List[torch.Tensor]:
        """Extract planned action sequence."""
        plan = []
        current = self.root
        for _ in range(self.depth):
            if len(current.children) == 0:
                break
            best_child = max(current.children, key=lambda x: x.visits)
            plan.append(best_child.action)
            current = best_child
        return plan