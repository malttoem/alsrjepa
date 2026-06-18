import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import math


class MCTSNode:
    """Node in Monte Carlo Tree Search with proper state representation."""
    
    def __init__(self, state: torch.Tensor, parent: Optional['MCTSNode'] = None, action: Optional[torch.Tensor] = None, untried_actions: Optional[List[torch.Tensor]] = None):
        self.state = state
        self.parent = parent
        self.children: List['MCTSNode'] = []
        self.visits = 0
        self.value = 0.0
        self.action = action
        self.untried_actions: List[torch.Tensor] = untried_actions or []
    
    def ucb(self, c: float = 1.41) -> float:
        """Upper Confidence Bound for node selection with exploration constant."""
        if self.visits == 0:
            return float('inf')
        if self.parent is None or self.parent.visits == 0:
            return self.value / max(self.visits, 1)
        return (self.value / self.visits) + c * math.sqrt(math.log(self.parent.visits) / self.visits)
    
    def backpropagate(self, reward: float):
        """Backpropagate reward through tree."""
        self.visits += 1
        self.value += reward
        if self.parent:
            self.parent.backpropagate(reward)
    
    def is_fully_expanded(self) -> bool:
        """Check if all actions have been tried."""
        return len(self.untried_actions) == 0
    
    def best_child(self, c: float = 1.41) -> 'MCTSNode':
        """Select child with highest UCB value."""
        return max(self.children, key=lambda x: x.ucb(c))


class MCTSPlanner(nn.Module):
    """Production-ready MCTS planner with adaptive branching and learned policy."""
    
    def __init__(self, world_model: Optional[nn.Module] = None, num_simulations: int = 100, 
                 depth: int = 10, action_dim: int = 32, use_learned_policy: bool = True):
        super().__init__()
        self.world_model = world_model
        self.num_simulations = num_simulations
        self.max_depth = depth
        self.action_dim = action_dim
        self.use_learned_policy = use_learned_policy
        
        # Learnable policy for action generation (replaces random actions)
        if use_learned_policy:
            self.policy_network = nn.Sequential(
                nn.Linear(action_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim),
                nn.Tanh()
            )
        
        # Value network for state evaluation
        self.value_network = nn.Sequential(
            nn.Linear(action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        self.root: Optional[MCTSNode] = None
        self.plans_history: List[List[torch.Tensor]] = []
    
    def generate_action_candidates(self, state: torch.Tensor, num_actions: int = 8) -> List[torch.Tensor]:
        """Generate meaningful action candidates using learned policy."""
        if self.use_learned_policy and hasattr(self, 'policy_network'):
            # Use learned policy to generate diverse actions
            # Ensure state has correct dimension (action_dim)
            if state.dim() == 1:
                state = state.unsqueeze(0)
            
            # Project state to action_dim if needed
            if state.shape[-1] != self.action_dim:
                if not hasattr(self, 'state_projection'):
                    self.state_projection = nn.Linear(state.shape[-1], self.action_dim).to(state.device)
                state = self.state_projection(state)
            
            base_action = self.policy_network(state)
            
            # Add noise for exploration
            actions = []
            for _ in range(num_actions):
                noise = torch.randn_like(base_action) * 0.3
                action = torch.clamp(base_action + noise, -1.0, 1.0)
                actions.append(action)
            return actions
        else:
            # Fallback to bounded random actions
            return [torch.clamp(torch.randn(1, self.action_dim), -1.0, 1.0) for _ in range(num_actions)]
    
    def select_action(self, state: torch.Tensor, action_candidates: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """Select best action using MCTS."""
        if action_candidates is None:
            action_candidates = self.generate_action_candidates(state, num_actions=8)
        
        # Initialize root node
        self.root = MCTSNode(state, untried_actions=action_candidates)
        
        # Run simulations
        for _ in range(self.num_simulations):
            self._simulate(self.root, depth=0)
        
        # Select best action based on visits
        if self.root.children:
            best_child = max(self.root.children, key=lambda x: x.visits)
            return best_child.action if best_child.action is not None else action_candidates[0]
        else:
            return action_candidates[0]
    
    def plan(self, initial_state: torch.Tensor, num_actions: int = 8) -> torch.Tensor:
        """Plan sequence of actions from initial state."""
        if initial_state.dim() == 1:
            initial_state = initial_state.unsqueeze(0)
        
        # Generate action candidates adaptively based on state
        action_candidates = self.generate_action_candidates(
            initial_state.squeeze(0) if initial_state.dim() > 1 else initial_state,
            num_actions=min(num_actions, 16)  # Adaptive branching
        )
        
        # Initialize root node
        self.root = MCTSNode(initial_state, untried_actions=action_candidates)
        
        # Run simulations
        for sim in range(self.num_simulations):
            self._simulate(self.root, depth=0)
        
        # Extract best action
        if self.root.children:
            # Choose based on both value and visits
            best_child = max(self.root.children, key=lambda x: x.visits * (x.value / max(x.visits, 1)))
            best_action = best_child.action if best_child.action is not None else action_candidates[0]
        else:
            best_action = action_candidates[0]
        
        # Store plan history
        plan = self.get_plan()
        self.plans_history.append(plan)
        
        return best_action
    
    def _simulate(self, node: MCTSNode, depth: int) -> float:
        """Single MCTS simulation with proper expansion and rollout."""
        if depth >= self.max_depth:
            # Evaluate leaf node
            return self._evaluate_state(node.state).item()
        
        # Selection: traverse tree using UCB
        current = node
        while current.is_fully_expanded() and current.children:
            current = current.best_child()
        
        # Expansion: add a new child
        if not current.is_fully_expanded():
            action = current.untried_actions.pop(0)
            next_state = self._apply_action(current.state, action)
            child = MCTSNode(next_state, parent=current, action=action)
            current.children.append(child)
            current = child
        
        # Rollout: simulate to end and evaluate
        rollout_value = self._rollout(current.state, depth)
        
        # Backpropagation
        current.backpropagate(rollout_value)
        
        return rollout_value
    
    def _apply_action(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Apply action to state using world model or simple dynamics."""
        if self.world_model is not None:
            try:
                next_state, _ = self.world_model(state, action)
                return next_state.detach()
            except Exception:
                pass
        
        # Fallback: simple state transition
        if state.shape[-1] == self.action_dim:
            return state + 0.1 * action
        else:
            # Project action to state space
            return state + 0.1 * torch.cat([action, torch.zeros(state.shape[-1] - self.action_dim, device=state.device)])
    
    def _evaluate_state(self, state: torch.Tensor) -> torch.Tensor:
        """Evaluate state using value network."""
        if state.dim() > 2:
            state = state.squeeze(0)
        
        # Project state to action_dim if needed for value network
        if state.shape[-1] != self.action_dim:
            if not hasattr(self, 'value_projection'):
                self.value_projection = nn.Linear(state.shape[-1], self.action_dim).to(state.device)
            state = self.value_projection(state)
        
        return self.value_network(state)
    
    def _rollout(self, state: torch.Tensor, current_depth: int) -> float:
        """Rollout policy to estimate state value."""
        remaining_depth = self.max_depth - current_depth
        current_state = state
        
        for _ in range(min(remaining_depth, 5)):  # Limit rollout steps
            action = self.generate_action_candidates(current_state, num_actions=1)[0]
            current_state = self._apply_action(current_state, action)
        
        value = self._evaluate_state(current_state)
        # Ensure scalar output
        if value.dim() > 0:
            return value.mean().item()
        return value.item()
    
    def get_plan(self) -> List[torch.Tensor]:
        """Extract planned action sequence from root to best leaf."""
        if self.root is None:
            return []
        
        plan = []
        current = self.root
        
        for _ in range(self.max_depth):
            if not current.children:
                break
            
            # Select child with most visits
            best_child = max(current.children, key=lambda x: x.visits)
            
            if best_child.action is not None:
                plan.append(best_child.action)
            
            current = best_child
        
        return plan
    
    def get_statistics(self) -> Dict[str, float]:
        """Get MCTS statistics for monitoring."""
        if self.root is None:
            return {}
        
        total_visits = sum(c.visits for c in self.root.children) if self.root.children else 0
        avg_value = sum(c.value / max(c.visits, 1) for c in self.root.children) / max(len(self.root.children), 1)
        
        return {
            'total_visits': total_visits,
            'num_children': len(self.root.children),
            'avg_value': avg_value,
            'best_value': max((c.value / max(c.visits, 1) for c in self.root.children), default=0.0)
        }