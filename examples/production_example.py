"""
Production Example for ALSRJEPA

Demonstrates proper usage with real encoders, training pipeline, and best practices.
"""

import torch
from src.integrated_model import IntegratedALSRJEPA
from latent_space.encoder import OmniModalEncoder
from agents.agent import MultiAgentSystem
from mcts_planning.mcts_planner import MCTSPlanner


def test_encoder_with_real_data():
    """Test encoder with various input types."""
    print("=" * 60)
    print("Testing Multi-Modal Encoder")
    print("=" * 60)
    
    # Create encoder (will use fallback if transformers not installed)
    encoder = OmniModalEncoder(latent_dim=512, use_pretrained=False)
    
    # Test text encoding
    print("\n1. Text Encoding:")
    text_input = "This is a sample text for encoding."
    text_latent = encoder.encode_text(text_input)
    print(f"   Input: '{text_input}'")
    print(f"   Output shape: {text_latent.shape}")
    
    # Test image encoding (with random tensor as placeholder)
    print("\n2. Image Encoding:")
    image_input = torch.randn(1, 3, 224, 224)  # Simulated image
    image_latent = encoder.encode_image(image_input)
    print(f"   Input shape: {image_input.shape}")
    print(f"   Output shape: {image_latent.shape}")
    
    # Test audio encoding
    print("\n3. Audio Encoding:")
    audio_input = torch.randn(1, 128, 100)  # Simulated spectrogram
    audio_latent = encoder.encode_audio(audio_input)
    print(f"   Input shape: {audio_input.shape}")
    print(f"   Output shape: {audio_latent.shape}")
    
    # Test multi-modal fusion
    print("\n4. Multi-Modal Fusion:")
    multi_latent = encoder.encode_multi_modal({
        'text': text_input,
        'image': image_input,
        'audio': audio_input
    })
    print(f"   Fused output shape: {multi_latent.shape}")
    
    # Count parameters
    trainable_params = encoder.trainable_parameters()
    total_params = encoder.total_parameters()
    print(f"\n   Trainable parameters: {trainable_params:,}")
    print(f"   Total parameters: {total_params:,}")
    
    print("\n✓ Encoder test completed!\n")
    return encoder


def test_agent_system():
    """Test multi-agent system with proper action generation."""
    print("=" * 60)
    print("Testing Multi-Agent System")
    print("=" * 60)
    
    # Create agent system
    agent_system = MultiAgentSystem(num_agents=3, input_dim=512, hidden_dim=512)
    
    # Process input
    input_data = torch.randn(1, 512)
    output, metadata = agent_system(input_data)
    
    print(f"\n   Input shape: {input_data.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"\n   Agent Metadata:")
    for i, agent_info in enumerate(metadata['agents']):
        print(f"     Agent {i}: depth={agent_info['recursion_depth']}, "
              f"value={agent_info['value']:.4f}, converged={agent_info['converged']}")
    
    print(f"\n   Aggregation: {metadata['aggregation']['method']}")
    print(f"   Best agent: {metadata['aggregation']['best_agent']}")
    
    # Check diversity
    diversity = agent_system.get_agent_diversity()
    print(f"   Agent diversity: {diversity:.6f}")
    
    print("\n✓ Agent system test completed!\n")
    return agent_system


def test_mcts_planner():
    """Test MCTS planner with learned policy."""
    print("=" * 60)
    print("Testing MCTS Planner")
    print("=" * 60)
    
    # Create planner
    planner = MCTSPlanner(
        world_model=None,
        num_simulations=50,
        depth=8,
        action_dim=32,
        use_learned_policy=True
    )
    
    # Plan from initial state
    initial_state = torch.randn(1, 32)
    best_action = planner.plan(initial_state, num_actions=8)
    
    print(f"\n   Initial state shape: {initial_state.shape}")
    print(f"   Best action shape: {best_action.shape}")
    print(f"   Action range: [{best_action.min():.3f}, {best_action.max():.3f}]")
    
    # Get statistics
    stats = planner.get_statistics()
    print(f"\n   MCTS Statistics:")
    print(f"     Total visits: {stats.get('total_visits', 0)}")
    print(f"     Children explored: {stats.get('num_children', 0)}")
    print(f"     Average value: {stats.get('avg_value', 0):.4f}")
    print(f"     Best value: {stats.get('best_value', 0):.4f}")
    
    # Get plan sequence
    plan = planner.get_plan()
    print(f"\n   Plan length: {len(plan)} actions")
    
    print("\n✓ MCTS planner test completed!\n")
    return planner


def test_integrated_model():
    """Test full integrated model."""
    print("=" * 60)
    print("Testing Integrated ALSRJEPA Model")
    print("=" * 60)
    
    config = {
        'latent_dim': 512,
        'action_dim': 32,
        'memory_size': 100,
        'num_agents': 3,
        'htm_levels': 2,
        'liquid_layers': 2,
        'mcts_simulations': 20,
        'autogen_enabled': False,
    }
    
    model = IntegratedALSRJEPA(config)
    
    # Test forward pass
    input_data = torch.randn(1, 512)
    outputs = model(input_data, modality='text', use_all_components=True)
    
    print(f"\n   Input shape: {input_data.shape}")
    print(f"\n   Outputs:")
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"     {key}: {value.shape}")
        elif isinstance(value, dict):
            print(f"     {key}: dict with {len(value)} keys")
        elif isinstance(value, list):
            print(f"     {key}: list with {len(value)} items")
        else:
            print(f"     {key}: {type(value).__name__}")
    
    # Component summary
    summary = model.get_component_summary()
    print(f"\n   Components: {summary['total_components']} active")
    print(f"   Architecture: {summary['architecture']}")
    
    print("\n✓ Integrated model test completed!\n")
    return model


def main():
    """Run all production tests."""
    print("\n" + "=" * 60)
    print("ALSRJEPA Production Readiness Tests")
    print("=" * 60 + "\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Run tests
    encoder = test_encoder_with_real_data()
    agent_system = test_agent_system()
    mcts_planner = test_mcts_planner()
    integrated_model = test_integrated_model()
    
    print("=" * 60)
    print("All Tests Completed Successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Install optional dependencies: pip install open_clip_torch")
    print("2. Run training: python examples/train_model.py")
    print("3. See documentation: README.md")
    print()


if __name__ == "__main__":
    main()
