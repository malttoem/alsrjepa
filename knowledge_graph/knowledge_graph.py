import torch
import torch.nn as nn
import networkx as nx
from typing import Dict, List, Tuple

class KnowledgeGraphNode:
    """Represents a node in the knowledge graph."""
    
    def __init__(self, node_id: str, modalities: Dict[str, torch.Tensor] = None):
        self.node_id = node_id
        self.modalities = modalities or {}  # {text_emb, image_emb, audio_emb, ...}
        self.aggregated_embedding = None
    
    def aggregate_embeddings(self) -> torch.Tensor:
        """Aggregate multimodal embeddings."""
        embeddings = list(self.modalities.values())
        if embeddings:
            self.aggregated_embedding = torch.stack(embeddings).mean(dim=0)
        return self.aggregated_embedding

class IntermodalKnowledgeGraph:
    """Knowledge graph with intermodal semantic relationships."""
    
    def __init__(self):
        self.graph = nx.DiGraph()
        self.nodes_dict = {}
    
    def add_node(self, node: KnowledgeGraphNode):
        """Add node to graph."""
        self.nodes_dict[node.node_id] = node
        self.graph.add_node(node.node_id, embedding=node.aggregate_embeddings())
    
    def add_edge(self, source: str, target: str, relation: str = "related"):
        """Add edge between nodes."""
        self.graph.add_edge(source, target, relation=relation)
    
    def get_semantic_neighbors(self, node_id: str, modality: str) -> List[str]:
        """Get semantically similar neighbors in specific modality."""
        if node_id not in self.nodes_dict:
            return []
        
        current_embedding = self.nodes_dict[node_id].modalities.get(modality)
        if current_embedding is None:
            return []
        
        neighbors = []
        for neighbor_id in self.graph.neighbors(node_id):
            neighbor_embedding = self.nodes_dict[neighbor_id].modalities.get(modality)
            if neighbor_embedding is not None:
                similarity = torch.cosine_similarity(current_embedding.unsqueeze(0), 
                                                     neighbor_embedding.unsqueeze(0)).item()
                if similarity > 0.7:  # Threshold
                    neighbors.append((neighbor_id, similarity))
        
        # Sort by similarity
        neighbors.sort(key=lambda x: x[1], reverse=True)
        return [n[0] for n in neighbors]
    
    def propagate_knowledge(self, source_id: str, hops: int = 2) -> Dict[str, List[str]]:
        """Propagate knowledge through graph."""
        try:
            paths = nx.single_source_shortest_path_length(self.graph, source_id, cutoff=hops)
            return paths
        except:
            return {}

class GraphNeuralNetworkLayer(nn.Module):
    """GNN layer for processing knowledge graph."""
    
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.activation = nn.ReLU()
    
    def forward(self, node_embeddings: torch.Tensor, adjacency_matrix: torch.Tensor) -> torch.Tensor:
        """GNN forward pass with aggregation."""
        aggregated = torch.matmul(adjacency_matrix, node_embeddings)
        return self.activation(self.linear(aggregated))