import os
import sys
import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.integrated_model import IntegratedALSRJEPA


def main():
    print("ALSRJEPA - Integrated Model with AutoGen Routing")

    config = {
        'latent_dim': 512,
        'action_dim': 32,
        'memory_size': 200,
        'num_agents': 3,
        'htm_levels': 2,
        'liquid_layers': 1,
        'mcts_simulations': 10,
        'autogen_enabled': False,
        'agents_config': [
            {'name': 'reasoner', 'role': 'reasoning'},
            {'name': 'vision', 'role': 'vision'},
            {'name': 'memory', 'role': 'memory'}
        ]
    }

    model = IntegratedALSRJEPA(config)
    input_data = torch.randn(1, 768)
    results = model(input_data, modality='text')

    print('AutoGen route status:', results['autogen_route']['status'])
    print('AutoGen selected agent:', results['autogen_route']['selected_agent']['name'])
    print('AutoGen execution status:', results['autogen_execution']['status'])
    print('Final output shape:', results['final_output'].shape)


if __name__ == '__main__':
    main()
