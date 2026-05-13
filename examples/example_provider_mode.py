import os
import sys
import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.integrated_model import IntegratedALSRJEPA


def main():
    print("ALSRJEPA - Provider Mode Example")

    config = {
        'latent_dim': 512,
        'action_dim': 32,
        'memory_size': 200,
        'autogen_enabled': True,
        'autogen_provider': os.getenv('ALSRJEPA_AUTOGEN_PROVIDER', 'local'),
        'autogen_credentials': {
            'api_key': os.getenv('ALSRJEPA_AUTOGEN_API_KEY', ''),
            'model': os.getenv('ALSRJEPA_AUTOGEN_MODEL', 'gpt-4.1')
        },
        'spacetimedb_url': os.getenv('ALSRJEPA_SPACETIME_DB_URL', None),
        'agents_config': [
            {'name': 'reasoner', 'role': 'reasoning'},
            {'name': 'vision', 'role': 'vision'},
            {'name': 'memory', 'role': 'memory'}
        ]
    }

    model = IntegratedALSRJEPA(config)
    input_data = torch.randn(1, 768)
    results = model(input_data, modality='text')

    print('Provider:', config['autogen_provider'])
    print('AutoGen enabled:', config['autogen_enabled'])
    print('Route status:', results['autogen_route']['status'])
    print('Execution mode:', results['autogen_execution']['mode'])
    print('Final output shape:', results['final_output'].shape)


if __name__ == '__main__':
    main()
