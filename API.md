# API Reference

## IntegratedALSRJEPA

The main class for the integrated ALSRJEPA model combining all 11 components.

### Initialization

```python
from src.integrated_model import IntegratedALSRJEPA

model = IntegratedALSRJEPA(config=None)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `config` | dict | None | Configuration dictionary (see Configuration section below) |

### Configuration Dictionary

```python
config = {
    'latent_dim': 512,           # int: Dimension of latent space (256-2048)
    'action_dim': 32,            # int: Dimension of action space
    'memory_size': 1000,         # int: Number of external memory slots
    'num_agents': 3,             # int: Number of parallel agents
    'htm_levels': 3,             # int: Hierarchical temporal memory levels (2-4)
    'liquid_layers': 2,          # int: Liquid neural network layers
    'mcts_simulations': 100,     # int: Monte Carlo tree search simulations
    'max_recursion': 10,         # int: Maximum recursion depth
    'scope_threshold': 0.7,      # float: Scope detection threshold (0.0-1.0)
    'use_pretrained_encoders': False,  # bool: Use pre-trained modal encoders
    'device': 'auto',            # str: 'cpu', 'cuda', or 'auto' (default)
}
```

### Methods

#### `forward(input_data, modality='text', **kwargs)`

Process input through the integrated model.

**Parameters:**
- `input_data` (torch.Tensor): Input tensor with shape (batch_size, feature_dim)
- `modality` (str): One of 'text', 'audio', 'image', 'video', 'sensor'. Default: 'text'
- `**kwargs` (dict): Optional additional arguments

**Returns:**
- `results` (dict): Dictionary with keys:
  - `latent_encoding` (torch.Tensor): Latent space representation
  - `final_output` (torch.Tensor): Final model output
  - `processing_metadata` (dict): Metadata about processing
    - `components_used` (list): Names of components used
    - `recursion_depth` (int): Actual recursion depth
    - `scope_score` (float): Scope detection confidence
    - `processing_time_ms` (float): Total processing time

**Example:**
```python
results = model(input_data, modality='text')
latent = results['latent_encoding']
output = results['final_output']
metadata = results['processing_metadata']
```

#### `set_config(config)`

Update model configuration.

**Parameters:**
- `config` (dict): Configuration dictionary with keys to update

**Example:**
```python
model.set_config({'latent_dim': 256, 'max_recursion': 5})
```

#### `to(device)`

Move model to device (CPU/GPU).

**Parameters:**
- `device` (str): Device identifier ('cpu', 'cuda', 'cuda:0', etc.)

**Returns:**
- `self`: For chaining

**Example:**
```python
model = model.to('cuda:0')
```

#### `eval()` / `train()`

Set model to evaluation or training mode.

**Example:**
```python
model.eval()  # Disable dropout, batch norm updates
with torch.no_grad():
    results = model(input_data)
```

### Properties

#### `config`

Get current configuration dictionary.

```python
current_config = model.config
print(current_config['latent_dim'])
```

#### `device`

Get current device.

```python
print(model.device)  # Output: device(type='cuda', index=0)
```

## Modal-Specific Encoders

### TextEncoder

Encodes text embeddings (e.g., BERT) to shared latent space.

```python
from src.modalities.text import TextEncoder

encoder = TextEncoder(input_dim=768, latent_dim=512)
latent = encoder(text_embedding)  # (batch, latent_dim)
```

### ImageEncoder

Encodes image features (e.g., ResNet) to shared latent space.

```python
from src.modalities.image import ImageEncoder

encoder = ImageEncoder(input_dim=2048, latent_dim=512)
latent = encoder(image_features)  # (batch, latent_dim)
```

### AudioEncoder

Encodes audio spectrogram features to shared latent space.

```python
from src.modalities.audio import AudioEncoder

encoder = AudioEncoder(input_dim=128, latent_dim=512)
latent = encoder(audio_features)  # (batch, latent_dim)
```

## Memory and State Management

### MemoryAugmentedNetwork

External memory with attention mechanisms.

```python
from src.memory_augmented import MemoryAugmentedNetwork

mem_net = MemoryAugmentedNetwork(
    latent_dim=512,
    memory_size=1000,
    num_heads=8
)

# Read from memory
latent_with_context = mem_net.read(latent_state)

# Write to memory
mem_net.write(latent_state, importance_score=0.8)
```

### MemoryStore

Persistent storage for session history and context.

```python
from src.memory import MemoryStore

store = MemoryStore(db_path='./memory.db')
store.save_state(state_id='session_1', state_data=latent_encoding)
retrieved_state = store.load_state('session_1')
store.close()
```

## Components

### WorldModel

Predicts future states in latent space.

```python
from src.world_models import WorldModel

world_model = WorldModel(latent_dim=512, num_steps=10)
future_states = world_model(current_state, actions)  # (batch, steps, latent_dim)
```

### NeuroSymbolicReasoner

Hybrid neural-symbolic reasoning.

```python
from src.neuro_symbolic import NeuroSymbolicReasoner

reasoner = NeuroSymbolicReasoner(latent_dim=512, num_rules=50)
reasoning_output = reasoner(latent_state)
```

### MCTSPlanner

Monte Carlo Tree Search for action planning.

```python
from src.mcts_planning import MCTSPlanner

planner = MCTSPlanner(
    action_dim=32,
    latent_dim=512,
    num_simulations=100
)
action_sequence = planner.plan(current_state, goal_state)
```

### CausalInference

Causal reasoning and counterfactual analysis.

```python
from src.causal_inference import CausalInference

causal = CausalInference(latent_dim=512)
causal_effect = causal.infer_effect(state, action)
counterfactual = causal.counterfactual(state, intervention)
```

## Utilities

### Device Management

```python
import torch
from src.utils import get_device, move_to_device

device = get_device()  # Auto-detect best device
tensor = move_to_device(tensor, device)
```

### Configuration Validation

```python
from src.utils import validate_config

is_valid = validate_config(config)
if not is_valid:
    config = validate_config(config, auto_fix=True)
```

## Error Handling

### Common Exceptions

```python
from src.exceptions import (
    ALSRJEPAError,
    ConfigurationError,
    ModalityError,
    MemoryError
)

try:
    results = model(input_data, modality='unknown')
except ModalityError as e:
    print(f"Unsupported modality: {e}")

try:
    model.set_config({'invalid_key': 123})
except ConfigurationError as e:
    print(f"Configuration error: {e}")
```

## Type Hints

All functions use Python type hints for IDE support:

```python
from typing import Dict, List, Tuple
import torch

def process_batch(
    inputs: List[torch.Tensor],
    config: Dict[str, int]
) -> Tuple[torch.Tensor, Dict]:
    """Process batch of inputs."""
    ...
```

## Performance Monitoring

### Timing

```python
import time

start = time.time()
results = model(input_data)
elapsed_ms = (time.time() - start) * 1000
print(f"Processing time: {elapsed_ms:.2f}ms")
```

### Memory Usage

```python
import torch

if torch.cuda.is_available():
    print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f}GB")
    print(f"GPU memory reserved: {torch.cuda.memory_reserved() / 1e9:.2f}GB")
```

### Profiling

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

results = model(input_data)

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(10)  # Top 10 functions
```

## Examples

See `examples/` directory for complete working examples:

- `example_basic_usage.py` - Simple text processing
- `example_multimodal.py` - Image + text fusion
- `example_custom_config.py` - Custom configuration
- `example_advanced_reasoning.py` - Advanced features

## Versioning

API version: **0.1.0**

Version compatibility:
- ALSRJEPA v0.2.0+ uses this API
- Backward compatibility guaranteed within minor versions
- Breaking changes documented in [CHANGELOG.md](CHANGELOG.md)

## Migration Guides

### From v0.1 to v0.2

No migration needed. All v0.1 code works with v0.2.

### From v0.2 to v1.0 (planned)

See CHANGELOG.md for breaking changes.

---

**Questions?** Open an issue or discussion on [GitHub](https://github.com/malttoem/alsrjepa)
