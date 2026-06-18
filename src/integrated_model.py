import torch
import torch.nn as nn
from orchestrator.orchestrator import Orchestrator
from world_models.world_model import WorldModel, ActiveInference
from neuro_symbolic.neuro_symbolic_model import NeuroSymbolicModel, SymbolicReasoner
from knowledge_graph.knowledge_graph import IntermodalKnowledgeGraph, KnowledgeGraphNode
from htm_module.htm_layer import TemporalMemoryModel
from memory_augmented.memory_augmented import MemoryAugmentedNeuralNetwork
from memory.spacetimedb_backend import SpaceTimeDBBackend
from diffusion_latent.diffusion_model import DiffusionModel
from mcts_planning.mcts_planner import MCTSPlanner
from liquid_networks.liquid_network import LiquidNeuralNetwork
from causal_inference.causal_model import CausalInferenceModel
from energy_models.energy_based_model import EBMDiffusionHybrid

class IntegratedALSRJEPA(nn.Module):
    """Integrated Advanced Latent Space Reasoning JEPA AI with all components."""
    
    def __init__(self, config: dict = None):
        super().__init__()
        
        default_config = {
            'latent_dim': 512,
            'action_dim': 32,
            'memory_size': 1000,
            'num_agents': 3,
            'htm_levels': 3,
            'liquid_layers': 2,
            'mcts_simulations': 100,
            'autogen_enabled': False,
            'autogen_provider': 'local',
            'autogen_credentials': {},
            'spacetimedb_url': None,
            'agents_config': [
                {'name': 'reasoner', 'role': 'reasoning'},
                {'name': 'vision', 'role': 'vision'},
                {'name': 'memory', 'role': 'memory'}
            ]
        }

        self.config = {**default_config, **(config or {})}
        self.latent_dim = self.config['latent_dim']
        
        # Core JEPA components
        self.orchestrator = Orchestrator(
            autogen_enabled=self.config.get('autogen_enabled', False),
            agents_config=self.config.get('agents_config'),
            provider=self.config.get('autogen_provider'),
            provider_credentials=self.config.get('autogen_credentials'),
            spacetimedb_url=self.config.get('spacetimedb_url'),
            latent_dim=self.latent_dim,
            use_pretrained_encoders=self.config.get('use_pretrained_encoders', False)
        )
        
        # World Models + Active Inference
        self.world_model = WorldModel(self.latent_dim, self.config['action_dim'])
        self.active_inference = ActiveInference(self.world_model)
        
        # Neuro-Symbolic reasoning
        symbolic_reasoner = SymbolicReasoner({'ai': 'learned', 'model': 'neural'})
        self.neuro_symbolic = NeuroSymbolicModel(self.latent_dim, symbolic_reasoner)
        
        # Knowledge Graph with intermodal semantics
        self.knowledge_graph = IntermodalKnowledgeGraph()
        
        # Hierarchical Temporal Memory
        self.htm = TemporalMemoryModel(self.latent_dim, levels=self.config['htm_levels'])

        # Memory-Augmented Network
        self.memory_augmented = MemoryAugmentedNeuralNetwork(
            self.latent_dim, self.latent_dim, self.config['memory_size']
        )

        # SpaceTimeDB-inspired memory backend
        self.spacetimedb = SpaceTimeDBBackend(remote_url=self.config.get('spacetimedb_url'))

        # Diffusion in latent space
        self.diffusion_model = DiffusionModel(self.latent_dim)

        # MCTS Planning - pass action_dim explicitly
        self.mcts_planner = MCTSPlanner(
            self.world_model, 
            self.config['mcts_simulations'],
            action_dim=self.config['action_dim']
        )

        # Liquid Neural Networks
        self.liquid_net = LiquidNeuralNetwork(
            self.latent_dim, self.latent_dim, self.latent_dim, 
            num_layers=self.config['liquid_layers']
        )
        
        # Causal Inference
        self.causal_model = CausalInferenceModel(self.latent_dim)
        
        # Energy-Based Models + Diffusion Hybrid
        self.ebm_diffusion = EBMDiffusionHybrid(self.latent_dim)
    
    def forward(self, input_data: torch.Tensor, modality: str, use_all_components: bool = True) -> dict:
        """
        Integrated forward pass through all components.
        
        Args:
            input_data: Input tensor
            modality: Type of input (text, image, audio, etc.)
            use_all_components: Whether to use all advanced components
        
        Returns:
            dict with outputs from all components
        """
        
        # 1. Encode to latent space
        latent = self.orchestrator.encoder(modality, input_data)

        # Autogen-like task routing
        task = {
            'type': 'latent_analysis',
            'modality': modality,
            'shape': list(input_data.shape),
            'latent_summary': {
                'mean': latent.mean().item(),
                'std': latent.std().item()
            }
        }
        autogen_route = self.orchestrator.dispatch_task(task)
        autogen_execution = self.orchestrator.dispatch_and_execute_task(task)

        # 2. Memory-augmented processing
        mem_output, mem_state = self.memory_augmented(latent)
        
        # 3. Temporal reasoning (HTM)
        temporal_reasoning = self.htm(mem_state)
        
        # 4. Neuro-symbolic integration
        symbolic_facts = ['input_received', 'processing_started']
        neuro_symbolic_output = self.neuro_symbolic(temporal_reasoning, symbolic_facts)
        
        # 5. Liquid network processing
        liquid_output = self.liquid_net(neuro_symbolic_output)
        
        # 6. Causal reasoning
        causal_output = self.causal_model(liquid_output)
        
        # 7. Planning with MCTS
        planned_action = self.mcts_planner.plan(causal_output)
        planned_sequence = self.mcts_planner.get_plan()
        
        # 8. Active inference for decision validation
        # Match batch size for action candidates
        batch_size = causal_output.shape[0] if causal_output.dim() > 1 else 1
        action_candidates = torch.randn(batch_size, self.config['action_dim'])
        best_action = self.active_inference.select_action(causal_output, action_candidates)
        
        # 9. Diffusion-based refinement
        refined_latent = self.diffusion_model.generate((1, self.latent_dim), num_steps=10)
        
        # 10. EBM + Diffusion hybrid generation
        final_output = self.ebm_diffusion.integrated_generation(causal_output)

        # Store a lightweight history snapshot in SpaceTimeDB-inspired backend
        self.spacetimedb.store(latent, {
            'modality': modality,
            'components': self.get_component_summary()['components']
        }, {
            'action': best_action.tolist() if hasattr(best_action, 'tolist') else str(best_action),
            'status': 'completed'
        })
        
        results = {
            'latent_encoding': latent,
            'memory_augmented': mem_output,
            'temporal_reasoning': temporal_reasoning,
            'neuro_symbolic': neuro_symbolic_output,
            'liquid_output': liquid_output,
            'causal_output': causal_output,
            'planned_action': planned_action,
            'action_sequence': planned_sequence,
            'validated_action': best_action,
            'autogen_route': autogen_route,
            'autogen_execution': autogen_execution,
            'refined_latent': refined_latent,
            'final_output': final_output,
            'processing_metadata': {
                'modality': modality,
                'latent_dim': self.latent_dim,
                'components_used': [
                    'world_models', 'active_inference', 'neuro_symbolic',
                    'knowledge_graph', 'htm', 'memory_augmented', 'diffusion',
                    'mcts', 'liquid_networks', 'causal_inference', 'ebm'
                ]
            }
        }
        
        return results
    
    def get_component_summary(self) -> dict:
        """Get summary of all integrated components."""
        return {
            'total_components': 11,
            'components': [
                'World Models + Active Inference',
                'Neuro-Symbolic AI',
                'Knowledge Graph with Intermodal Semantics',
                'Hierarchical Temporal Memory (HTM)',
                'Memory-Augmented Neural Networks',
                'Diffusion Models in Latent Space',
                'Planning via Monte Carlo Tree Search',
                'Liquid Neural Networks',
                'Self-Supervised Learning (via memory)',
                'Causal Inference Models',
                'Energy-Based Models'
            ],
            'architecture': 'Recursive Multi-Agent JEPA',
            'processing_location': 'Latent Space',
            'optimization': 'Edge-compatible with recursive refinement'
        }