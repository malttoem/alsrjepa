# CONFIG.md

## Configuração do ALSRJEPA

### Variáveis de Ambiente

```bash
# Logging
export ALSRJEPA_LOG_LEVEL=INFO  # DEBUG, INFO, WARNING, ERROR
export ALSRJEPA_LOG_FILE=logs/alsrjepa.log

# Computing
export ALSRJEPA_DEVICE=cuda      # cuda, cpu, mps
export ALSRJEPA_MAX_MEMORY=8G    # Max GPU memory

# Development
export ALSRJEPA_DEBUG=False
export ALSRJEPA_SEED=42

# Paths
export ALSRJEPA_DATA_DIR=./data
export ALSRJEPA_MODEL_DIR=./models
export ALSRJEPA_CACHE_DIR=./.cache

# Optional AutoGen provider settings
export ALSRJEPA_AUTOGEN_PROVIDER=openai
export ALSRJEPA_AUTOGEN_API_KEY=your_api_key_here
export ALSRJEPA_AUTOGEN_MODEL=gpt-4.1

# Optional remote SpaceTimeDB settings
export ALSRJEPA_SPACETIME_DB_URL=https://example-spacetimedb-host
export ALSRJEPA_SPACETIME_DB_HTTP=false  # set true to use remote HTTP requests instead of stub/local mode
```

### Configuração Padrão (config.yaml)

```yaml
# Model Configuration
model:
  latent_dim: 512
  action_dim: 32
  hidden_dim: 512
  num_heads: 8
  dropout: 0.1

# Agent Configuration
agents:
  num_agents: 3
  max_recursion: 10
  recursion_threshold: 0.85

# Memory Configuration
memory:
  size: 1000
  retention_days: 90
  compression: gzip

# Training Configuration
training:
  batch_size: 32
  learning_rate: 0.0001
  epochs: 100
  validation_split: 0.2

# Inference Configuration
inference:
  device: cuda
  precision: float32
  batch_size: 64

# Components Configuration
components:
  world_models:
    enabled: true
    prediction_steps: 5
  
  htm:
    enabled: true
    levels: 3
    pooling_size: 16
  
  mcts:
    enabled: true
    simulations: 100
    depth: 10
  
  diffusion:
    enabled: true
    timesteps: 1000
    guidance_scale: 7.5

# AutoGen / External Providers
providers:
  autogen:
    enabled: false
    provider: openai
    credentials:
      api_key: "YOUR_API_KEY"
      model: "gpt-4.1"

# Logging
logging:
  level: INFO
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  handlers:
    - console
    - file
```

### Profiles Pré-configurados

#### Development Profile
```python
config_dev = {
    'latent_dim': 256,
    'batch_size': 8,
    'max_recursion': 3,
    'device': 'cpu',
    'debug': True
}
```

#### Production Profile
```python
config_prod = {
    'latent_dim': 512,
    'batch_size': 64,
    'max_recursion': 10,
    'device': 'cuda',
    'precision': 'float32',
    'max_memory': '8GB'
}
```

#### Edge Profile
```python
config_edge = {
    'latent_dim': 256,
    'batch_size': 4,
    'max_recursion': 5,
    'device': 'cpu',
    'precision': 'int8',
    'quantized': True,
    'pruned': True
}
```

### Uso em Código

```python
from src.integrated_model import IntegratedALSRJEPA
import yaml

# Load configuration
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Override specific settings
config['model']['latent_dim'] = 1024

# Create model
model = IntegratedALSRJEPA(config['model'])
```

### Performance Tuning

#### GPU Optimization
```python
import torch
torch.cuda.set_per_process_memory_fraction(0.8)  # 80% of GPU
torch.backends.cudnn.benchmark = True  # Auto-tune algorithms
```

#### CPU Optimization
```python
import torch
torch.set_num_threads(8)
torch.set_num_interop_threads(4)
```

#### Memory Optimization
```python
# Gradient checkpointing
model = torch.utils.checkpoint.checkpoint(
    model,
    input_data,
    use_reentrant=False
)

# Mixed precision
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
with autocast():
    output = model(input_data)
```

---

**Version**: 0.1.0  
**Last Updated**: May 08, 2026
