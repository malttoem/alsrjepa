# alsrjepa

## Agentic Latent Space Reasoning (JEPA-inspired)

alsrjepa is a research-oriented codebase exploring omni-modal AI that performs reasoning in latent space. The project integrates ideas from JEPA, multi-agent recursion, Agent-Native Research Artifacts (ARRA), and SpaceTimeDB-inspired memory systems.

### Key Features

- Omni-modal: text, audio, image, and video support with cross-modal representations.
- Latent-space-first processing: sensor data and knowledge are integrated in latent space before any natural language generation.
- Recursive multi-agent processing (ARRA-inspired).
- SpaceTimeDB-inspired memory and context preservation.
- Orchestrator loop for coordinating experts, subspaces, and recursion limits.
- Advanced techniques: attention-based memory, sparse attention, diffusion in latent space, MCTS planning, liquid networks, causal inference, and energy-based models.
- Designed for local/edge compute with optional provider integrations.

### Integrated Components (overview)

1. World Models + Active Inference
2. Neuro-Symbolic reasoning
3. Knowledge Graphs + GNNs
4. Hierarchical Temporal Memory (HTM)
5. Memory-Augmented Neural Networks
6. Diffusion Models in Latent Space
7. Monte Carlo Tree Search (MCTS)
8. Liquid Neural Networks
9. Self-Supervised Learning
10. Causal Inference Models
11. Energy-Based Models (EBM)

### Project Structure

```
alsrjepa/
├── src/                      # Core JEPA + integrated model
├── agents/                   # Multi-agent systems (recursive)
├── latent_space/             # Encoders and latent processing
├── orchestrator/             # Orchestrator (scope + recursion)
├── memory/                   # SpaceTimeDB-inspired memory
├── modalities/               # Multimodal handlers
├── world_models/             # World Models + Active Inference
├── neuro_symbolic/           # Neuro-Symbolic AI
├── knowledge_graph/          # Knowledge Graph + GNNs
├── htm_module/               # Hierarchical Temporal Memory
├── memory_augmented/         # Memory-Augmented Networks
├── diffusion_latent/         # Diffusion Models
├── mcts_planning/            # MCTS Planning
├── liquid_networks/          # Liquid Neural Networks
├── causal_inference/         # Causal Inference
├── energy_models/            # Energy-Based Models
├── tests/                    # Tests and validations
├── ARCHITECTURE.md           # Detailed architecture documentation
└── requirements.txt          # Dependencies
```

### Installation

```bash
# Clone the repository (replace <repository-url> with the project URL)
git clone <repository-url>
cd alsrjepa

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or on Windows
venv\\Scripts\\activate

# Install primary dependencies
pip install -r requirements.txt

# Optional / development dependencies
pip install -r requirements-optional.txt
pip install -r requirements-dev.txt
```

### Quick Start

```python
from src.integrated_model import IntegratedALSRJEPA
import torch

# Instantiate the integrated model
model = IntegratedALSRJEPA()

# Example input (e.g. an embedding)
input_data = torch.randn(1, 768)

# Run a forward pass (example)
results = model(input_data, modality='text')

# Access outputs
latent_encoding = results.get('latent_encoding')
final_output = results.get('final_output')
metadata = results.get('processing_metadata')

print(f"Components used: {metadata.get('components_used') if metadata else 'unknown'}")
```

### Examples

- `examples/example_autogen_spacetimedb.py`: AutoGen/A2A routing and SpaceTimeDB-inspired storage.
- `examples/example_integrated_autogen.py`: Integrated model with AutoGen task routing.
- `examples/example_provider_mode.py`: Provider mode example using environment variables.

### AutoGen Configuration

The project runs in a local-first mode by default. External provider integrations are optional and only used when credentials are supplied.

Example configuration when enabling AutoGen features:

```python
config = {
    'latent_dim': 512,
    'action_dim': 32,
    'memory_size': 200,
    'autogen_enabled': True,
    'spacetimedb_url': None,
    'agents_config': [
        {'name': 'reasoner', 'role': 'reasoning'},
        {'name': 'vision', 'role': 'vision'},
        {'name': 'memory', 'role': 'memory'}
    ]
}
model = IntegratedALSRJEPA(config)
```

### Provider Credentials (optional)

If you connect to an external provider, set environment variables such as:

```bash
export ALSRJEPA_AUTOGEN_PROVIDER=openai
export ALSRJEPA_AUTOGEN_API_KEY=your_api_key_here
export ALSRJEPA_AUTOGEN_MODEL=gpt-4.1
```

If these variables are not set, the system remains in local mode.

### Optional Remote SpaceTimeDB

To enable remote SpaceTimeDB-like storage, set:

```bash
export ALSRJEPA_SPACETIME_DB_URL=https://example-spacetimedb-host
export ALSRJEPA_SPACETIME_DB_HTTP=true  # enable HTTP calls to remote endpoint
```

If a remote URL is not provided, a local SQLite backend is used by default.

### Tests

```bash
# Run tests
pytest tests/ -v

# Run a specific test
pytest tests/test_basic.py::test_integrated_forward -v
```

### Documentation

- See [ARCHITECTURE.md](ARCHITECTURE.md) for diagrams and detailed technical documentation.
- Core integration: [src/integrated_model.py](src/integrated_model.py)

### Contributing

Contributions are welcome. Areas of interest include AutoGen integration, SpaceTimeDB backend, A2A protocol, edge validation, and performance optimizations. See CONTRIBUTING.md for guidelines.

### Roadmap

- v0.2: AutoGen integration
- v0.3: Native SpaceTimeDB backend
- v0.4: A2A and MCP protocol support
- v0.5: Edge device testing
- v1.0: Stable release with full documentation

### License

This project is distributed under [LICENSE] — see the LICENSE file for details.

### References

- JEPA (Meta): https://github.com/facebookresearch/jepa
- World Models: https://github.com/openai/world-models
- AutoGen: https://github.com/microsoft/autogen
- Mamba: https://github.com/state-spaces/mamba
- SpaceTimeDB: https://github.com/clockworklabs/SpacetimeDB

### Contact

- Maintainers: Project contributors
- Issues: GitHub Issues
- Discussions: GitHub Discussions
