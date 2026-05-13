"""
Exemplo 2: Demonstração de Componentes Individuais
====================================================

Este exemplo mostra como usar componentes individuais.
"""

import torch
import sys
sys.path.append('..')

from world_models.world_model import WorldModel, ActiveInference
from neuro_symbolic.neuro_symbolic_model import NeuroSymbolicModel, SymbolicReasoner
from knowledge_graph.knowledge_graph import IntermodalKnowledgeGraph, KnowledgeGraphNode
from htm_module.htm_layer import TemporalMemoryModel
from memory_augmented.memory_augmented import MemoryAugmentedNeuralNetwork

def demo_world_models():
    print("\n" + "=" * 80)
    print("Componente 1: World Models + Active Inference")
    print("=" * 80)
    
    wm = WorldModel(latent_dim=512, action_dim=32)
    ai = ActiveInference(wm)
    
    latent = torch.randn(1, 512)
    action = torch.randn(1, 32)
    
    print(f"Input latent shape: {latent.shape}")
    print(f"Action shape: {action.shape}")
    
    # Predict next state
    next_state, reward = wm(latent, action)
    print(f"✓ Predicted next state: {next_state.shape}, Reward: {reward.item():.4f}")
    
    # Active inference
    candidates = torch.randn(5, 32)
    best = ai.select_action(latent, candidates)
    print(f"✓ Best action selected (shape: {best.shape})")

def demo_neuro_symbolic():
    print("\n" + "=" * 80)
    print("Componente 2: Neuro-Symbolic AI")
    print("=" * 80)
    
    # Create reasoner with knowledge
    reasoner = SymbolicReasoner({
        'concept_1': 'car',
        'concept_2': 'vehicle',
        'concept_3': 'transportation'
    })
    
    # Add rules
    reasoner.add_rule('car', 'vehicle')
    reasoner.add_rule('vehicle', 'transportation')
    
    # Create model
    ns = NeuroSymbolicModel(latent_dim=512, symbolic_reasoner=reasoner)
    
    latent = torch.randn(1, 512)
    facts = ['car', 'vehicle']
    
    output = ns(latent, facts)
    explanation = ns.explain_decision(latent, facts)
    
    print(f"✓ Neuro-Symbolic output shape: {output.shape}")
    print(f"✓ Explanation: {explanation}")

def demo_knowledge_graph():
    print("\n" + "=" * 80)
    print("Componente 3: Knowledge Graph com Semântica Intermodal")
    print("=" * 80)
    
    kg = IntermodalKnowledgeGraph()
    
    # Add nodes with multimodal embeddings
    node_car = KnowledgeGraphNode('car', {
        'text': torch.randn(512),
        'image': torch.randn(512),
        'audio': torch.randn(512)
    })
    
    node_vehicle = KnowledgeGraphNode('vehicle', {
        'text': torch.randn(512),
        'image': torch.randn(512),
        'audio': torch.randn(512)
    })
    
    kg.add_node(node_car)
    kg.add_node(node_vehicle)
    kg.add_edge('car', 'vehicle', 'is_a')
    
    print(f"✓ Knowledge graph com {len(kg.graph.nodes)} nós e {len(kg.graph.edges)} arestas")
    
    # Get semantic neighbors
    neighbors = kg.get_semantic_neighbors('car', 'text')
    print(f"✓ Vizinhos semânticos (modalidade 'text'): {neighbors}")
    
    # Propagate knowledge
    paths = kg.propagate_knowledge('car', hops=2)
    print(f"✓ Propagação de conhecimento: {dict(paths)}")

def demo_htm():
    print("\n" + "=" * 80)
    print("Componente 4: Hierarchical Temporal Memory")
    print("=" * 80)
    
    htm = TemporalMemoryModel(input_size=512, levels=3)
    
    # Process sequence
    sequence = [torch.randn(1, 512) for _ in range(10)]
    print(f"Processando sequência de {len(sequence)} passos...")
    
    outputs = []
    for i, x in enumerate(sequence):
        out = htm(x)
        outputs.append(out)
    
    print(f"✓ Outputs shape: {outputs[0].shape}")
    
    # Get temporal prediction
    prediction = htm.get_temporal_prediction()
    print(f"✓ Predição temporal (baseada no histórico): shape {prediction.shape}")

def demo_memory_augmented():
    print("\n" + "=" * 80)
    print("Componente 5: Memory-Augmented Neural Networks")
    print("=" * 80)
    
    mam = MemoryAugmentedNeuralNetwork(
        input_dim=512,
        hidden_dim=512,
        memory_size=100
    )
    
    # Process sequence
    print("Processando sequência com leitura/escrita de memória...")
    
    for i in range(5):
        x = torch.randn(1, 512)
        output, state = mam(x)
        print(f"  Passo {i+1}: Output shape {output.shape}, State norm: {state.norm().item():.4f}")
    
    print("✓ Memória externa atualizada com histórico")

def main():
    print("\n" + "=" * 80)
    print("ALSRJEPA - Exemplos de Componentes Individuais")
    print("=" * 80)
    
    try:
        demo_world_models()
        demo_neuro_symbolic()
        demo_knowledge_graph()
        demo_htm()
        demo_memory_augmented()
        
        print("\n" + "=" * 80)
        print("✓ Todos os exemplos executados com sucesso!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n✗ Erro: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
