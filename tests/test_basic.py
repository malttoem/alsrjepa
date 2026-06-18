import pytest
import torch
from src.main import OmniModalJEPA
from src.integrated_model import IntegratedALSRJEPA
from world_models.world_model import WorldModel, ActiveInference
from neuro_symbolic.neuro_symbolic_model import NeuroSymbolicModel, SymbolicReasoner
from knowledge_graph.knowledge_graph import IntermodalKnowledgeGraph, KnowledgeGraphNode
from htm_module.htm_layer import TemporalMemoryModel
from memory_augmented.memory_augmented import MemoryAugmentedNeuralNetwork
from memory.spacetimedb_backend import SpaceTimeDBBackend
from agents.autogen_integration import AutoGenIntegration
from orchestrator.orchestrator import Orchestrator
from diffusion_latent.diffusion_model import DiffusionModel
from mcts_planning.mcts_planner import MCTSPlanner
from liquid_networks.liquid_network import LiquidNeuralNetwork
from causal_inference.causal_model import CausalInferenceModel
from energy_models.energy_based_model import EBMDiffusionHybrid

# Basic JEPA tests
def test_model_creation():
    model = OmniModalJEPA()
    assert model is not None

def test_forward_pass():
    model = OmniModalJEPA()
    x = torch.randn(1, 768)
    output = model(x)
    assert output.shape == (1, 512)

# Integrated model tests - use fallback encoder to avoid downloading models
def test_integrated_model_creation():
    model = IntegratedALSRJEPA({'use_pretrained_encoders': False})
    assert model is not None
    assert model.latent_dim == 512

def test_world_models():
    wm = WorldModel(512, 32)
    latent = torch.randn(1, 512)
    action = torch.randn(1, 32)
    next_state, reward = wm(latent, action)
    assert next_state.shape == (1, 512)
    assert reward.shape == (1, 1)

def test_active_inference():
    wm = WorldModel(512, 32)
    ai = ActiveInference(wm)
    latent = torch.randn(1, 512)
    action = torch.randn(1, 32)
    free_energy = ai.compute_expected_free_energy(latent, action)
    assert isinstance(free_energy, float)

def test_autogen_integration():
    autogen_integration = AutoGenIntegration(enabled=False, agents_config=[
        {'name': 'reasoner', 'role': 'reasoning'}
    ])
    task = {'type': 'analysis', 'content': 'evaluate latent state'}
    route = autogen_integration.route(task)
    assert route['status'] == 'disabled'
    assert route['selected_agent']['name'] == 'reasoner'
    result = autogen_integration.execute(task)
    assert result['status'] == 'mock_executed'

def test_spacetimedb_backend():
    backend = SpaceTimeDBBackend(db_path=':memory:')
    backend.store([0.1, 0.2, 0.3], {'modality': 'text'}, {'note': 'test'})
    results = backend.retrieve_recent(limit=1)
    assert len(results) == 1
    assert results[0][3] is not None

def test_spacetimedb_backend_remote_mode():
    backend = SpaceTimeDBBackend(remote_url='https://example-spacetimedb-host')
    assert backend.use_remote is True
    assert backend.backend_type == 'remote_stub'
    backend.store([0.1, 0.2, 0.3], {'modality': 'text'}, {'note': 'remote_test'})
    results = backend.retrieve_recent(limit=1)
    assert len(results) == 1
    assert results[0]['context']['modality'] == 'text'
    assert results[0]['changes']['note'] == 'remote_test'


def test_autogen_integration_remote_fallback():
    autogen_integration = AutoGenIntegration(enabled=True, provider='openai', provider_credentials={})
    task = {'type': 'analysis', 'content': 'evaluate latent state'}
    route = autogen_integration.route(task)
    assert route['status'] == 'local_fallback'
    assert route['fallback'] is True
    result = autogen_integration.execute(task)
    assert result['status'] == 'mock_executed'
    assert result['mode'] == 'local'


def test_orchestrator_remote_spacetimedb_config():
    orch = Orchestrator(
        autogen_enabled=False,
        agents_config=[{'name': 'reasoner', 'role': 'reasoning'}],
        spacetimedb_url='https://example-spacetimedb-host'
    )
    assert orch.history.use_remote is True
    assert orch.history.remote_url == 'https://example-spacetimedb-host'
    assert orch.history.backend_type == 'remote_stub'


def test_integrated_model_remote_spacetimedb_url():
    model = IntegratedALSRJEPA({'spacetimedb_url': 'https://example-spacetimedb-host', 'use_pretrained_encoders': False})
    assert model.spacetimedb.use_remote is True
    assert model.orchestrator.history.use_remote is True


def test_orchestrator_dispatch_execute():
    orch = Orchestrator(autogen_enabled=False, agents_config=[
        {'name': 'reasoner', 'role': 'reasoning'}
    ])
    task = {'type': 'analysis', 'content': 'run task'}
    route = orch.dispatch_task(task, execute=False)
    assert route['status'] == 'disabled'
    assert 'selected_agent' in route
    execution = orch.dispatch_and_execute_task(task)
    assert execution['status'] == 'disabled'
    assert 'execution' in execution

def test_neuro_symbolic():
    reasoner = SymbolicReasoner({'ai': 'learning', 'model': 'neural'})
    reasoner.add_rule('learning', 'improving')
    ns = NeuroSymbolicModel(512, reasoner)
    latent = torch.randn(1, 512)
    output = ns(latent, ['learning'])
    assert output.shape == (1, 512)

def test_knowledge_graph():
    kg = IntermodalKnowledgeGraph()
    node1 = KnowledgeGraphNode('car', {'text': torch.randn(512), 'image': torch.randn(512)})
    node2 = KnowledgeGraphNode('vehicle', {'text': torch.randn(512), 'image': torch.randn(512)})
    kg.add_node(node1)
    kg.add_node(node2)
    kg.add_edge('car', 'vehicle', 'is_a')
    assert len(kg.graph.nodes) == 2

def test_htm():
    htm = TemporalMemoryModel(512, levels=3)
    x = torch.randn(1, 512)
    output = htm(x)
    assert output.shape == (1, 512)

def test_memory_augmented():
    mam = MemoryAugmentedNeuralNetwork(512, 512, memory_size=100)
    x = torch.randn(1, 512)
    output, state = mam(x)
    assert output.shape == (1, 512)
    assert state.shape == (1, 512)

def test_diffusion_model():
    dm = DiffusionModel(512, timesteps=100)
    x = torch.randn(1, 512)
    predicted_noise = dm(x, 50)
    assert predicted_noise.shape == (1, 512)

def test_mcts_planning():
    wm = WorldModel(512, 32)
    planner = MCTSPlanner(wm, num_simulations=10, depth=3, action_dim=512)  # Match state dimension
    latent = torch.randn(1, 512)
    action = planner.plan(latent)
    assert action is not None

def test_liquid_network():
    lnn = LiquidNeuralNetwork(512, 512, 512, num_layers=2)
    x = torch.randn(1, 512)
    output = lnn(x)
    assert output.shape == (1, 512)

def test_causal_inference():
    ci = CausalInferenceModel(512)
    ci.causal_graph.add_causal_link('action', 'result')
    latent = torch.randn(1, 512)
    output = ci(latent)
    assert output.shape == (1, 512)

def test_energy_based_model():
    ebm = EBMDiffusionHybrid(512)
    z = torch.randn(1, 512)
    output = ebm.integrated_generation(z)
    assert output.shape == (1, 512)

def test_integrated_forward():
    model = IntegratedALSRJEPA({
        'latent_dim': 512,
        'action_dim': 32,
        'memory_size': 100,
        'num_agents': 2,
        'htm_levels': 2,
        'liquid_layers': 1,
        'mcts_simulations': 5,
        'use_pretrained_encoders': False
    })
    
    # Create dummy input
    input_data = torch.randn(1, 768)
    
    # Test forward pass
    results = model(input_data, 'text')
    
    # Verify outputs
    assert 'latent_encoding' in results
    assert 'final_output' in results
    assert 'processing_metadata' in results
    assert len(results['processing_metadata']['components_used']) == 11

def test_component_summary():
    model = IntegratedALSRJEPA({'use_pretrained_encoders': False})
    summary = model.get_component_summary()
    assert summary['total_components'] == 11
    assert len(summary['components']) == 11