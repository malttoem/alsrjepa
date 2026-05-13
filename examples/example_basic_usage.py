"""
Exemplo 1: Uso Básico do Modelo Integrado ALSRJEPA
=====================================================

Este exemplo demonstra como usar o modelo integrado com todos os 11 componentes
para uma tarefa simples de processamento multimodal.
"""

import torch
import sys
sys.path.append('..')

from src.integrated_model import IntegratedALSRJEPA

def main():
    print("=" * 80)
    print("ALSRJEPA - Advanced Latent Space Reasoning JEPA AI")
    print("Exemplo 1: Uso Básico")
    print("=" * 80)
    
    # 1. Instanciar o modelo
    print("\n[1] Criando modelo integrado...")
    config = {
        'latent_dim': 512,
        'action_dim': 32,
        'memory_size': 500,
        'num_agents': 2,
        'htm_levels': 3,
        'liquid_layers': 2,
        'mcts_simulations': 50
    }
    
    model = IntegratedALSRJEPA(config)
    print(f"✓ Modelo criado com configuração: {config}")
    
    # 2. Preparar input
    print("\n[2] Preparando input multimodal...")
    batch_size = 2
    input_text_embedding = torch.randn(batch_size, 768)  # Simulação de embedding BERT
    print(f"✓ Input shape: {input_text_embedding.shape}")
    
    # 3. Forward pass
    print("\n[3] Executando forward pass através dos 11 componentes...")
    results = model(input_text_embedding, modality='text')
    print("✓ Forward pass concluído")
    
    # 4. Analisar resultados
    print("\n[4] Análise dos resultados:")
    print("-" * 80)
    
    print(f"  • Latent Encoding shape: {results['latent_encoding'].shape}")
    print(f"  • Memory-Augmented Output shape: {results['memory_augmented'].shape}")
    print(f"  • Temporal Reasoning shape: {results['temporal_reasoning'].shape}")
    print(f"  • Neuro-Symbolic Output shape: {results['neuro_symbolic'].shape}")
    print(f"  • Liquid Network Output shape: {results['liquid_output'].shape}")
    print(f"  • Causal Output shape: {results['causal_output'].shape}")
    print(f"  • Final Output shape: {results['final_output'].shape}")
    
    # 5. Metadata
    print("\n[5] Metadata de Processamento:")
    print("-" * 80)
    metadata = results['processing_metadata']
    print(f"  • Modalidade: {metadata['modality']}")
    print(f"  • Dimensão latente: {metadata['latent_dim']}")
    print(f"  • Número de componentes: {len(metadata['components_used'])}")
    print(f"  • Componentes utilizados:")
    for i, comp in enumerate(metadata['components_used'], 1):
        print(f"      {i:2d}. {comp}")
    
    # 6. Resumo do modelo
    print("\n[6] Resumo do Modelo:")
    print("-" * 80)
    summary = model.get_component_summary()
    print(f"  • Total de componentes: {summary['total_components']}")
    print(f"  • Arquitetura: {summary['architecture']}")
    print(f"  • Localização de processamento: {summary['processing_location']}")
    print(f"  • Otimização: {summary['optimization']}")
    
    print("\n" + "=" * 80)
    print("✓ Exemplo 1 concluído com sucesso!")
    print("=" * 80)

if __name__ == "__main__":
    main()
