# Getting Started with ALSRJEPA

Welcome to ALSRJEPA! This guide will help you get up and running in **5 minutes**.

## Prerequisites

- Python 3.10 or later
- pip or conda
- 2GB disk space
- (Optional) CUDA 11.8+ for GPU acceleration

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/malttoem/alsrjepa.git
cd alsrjepa
```

### 2. Create a virtual environment

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify installation

```bash
pytest tests/ -q
```

You should see all tests pass. If you see failures, check the [Troubleshooting](#troubleshooting) section.

## Your First Model

Create a file `demo.py`:

```python
import torch
from src.integrated_model import IntegratedALSRJEPA

# Initialize the model with default config
model = IntegratedALSRJEPA()

# Create random input (e.g., BERT embedding)
input_data = torch.randn(1, 768)

# Forward pass through all 11 integrated components
results = model(input_data, modality='text')

# Access results
print("Latent encoding shape:", results['latent_encoding'].shape)
print("Final output shape:", results['final_output'].shape)
print("Components used:", results['processing_metadata']['components_used'])
```

Run it:
```bash
python demo.py
```

## Common Use Cases

### 1. Text Processing

```python
import torch
from src.integrated_model import IntegratedALSRJEPA

model = IntegratedALSRJEPA()

# Process text input (already embedded)
text_embedding = torch.randn(1, 768)
results = model(text_embedding, modality='text')
```

### 2. Image + Text Fusion

```python
# Image and text will be encoded to shared latent space
image_embedding = torch.randn(1, 512)  # e.g., ResNet output
text_embedding = torch.randn(1, 768)   # e.g., BERT output

# Process image
image_results = model(image_embedding, modality='image')

# Process text
text_results = model(text_embedding, modality='text')

# Both exist in shared latent space for semantic alignment
```

### 3. Configuration

```python
config = {
    'latent_dim': 512,           # Latent space dimension
    'action_dim': 32,            # Action space dimension
    'memory_size': 1000,         # External memory slots
    'num_agents': 3,             # Number of parallel agents
    'htm_levels': 3,             # Hierarchical temporal levels
    'liquid_layers': 2,          # Liquid neural network layers
    'mcts_simulations': 100,     # Monte Carlo tree search simulations
    'max_recursion': 10,         # Max recursion depth
    'scope_threshold': 0.7       # Scope detection threshold
}

model = IntegratedALSRJEPA(config)
results = model(input_data, modality='text')
```

## Next Steps

- **Architecture Deep Dive**: See [ARCHITECTURE.md](ARCHITECTURE.md) for technical details
- **Contributing**: Check [CONTRIBUTING.md](CONTRIBUTING.md) to contribute
- **Examples**: Browse `examples/` for more use cases
- **API Reference**: See `src/integrated_model.py` for the full API

## Troubleshooting

### Issue: Import error for `torch`
**Solution**: Make sure you've installed requirements:
```bash
pip install -r requirements.txt
```

### Issue: CUDA out of memory
**Solution**: Reduce batch size or latent dimension:
```python
config = {'latent_dim': 256, 'action_dim': 16}
model = IntegratedALSRJEPA(config)
```

### Issue: Tests fail
**Solution**: Check Python version and reinstall:
```bash
python --version  # Should be 3.10+
pip install --force-reinstall -r requirements.txt
pytest tests/ -v  # Verbose output
```

### Issue: Slow performance
**Solution**: 
1. Check if you're using GPU: `torch.cuda.is_available()`
2. Reduce `mcts_simulations` in config
3. Use smaller `latent_dim` for development

## Performance Tips

1. **GPU Acceleration**: Set `CUDA_VISIBLE_DEVICES=0` if you have multiple GPUs
2. **Batch Processing**: Process multiple inputs in parallel for throughput
3. **Memory**: Larger `memory_size` improves temporal reasoning but uses more RAM
4. **Quantization**: For edge devices, consider quantizing the model (see advanced docs)

## Documentation

- **[README.md](README.md)** - Project overview
- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Technical architecture
- **[CONTRIBUTING.md](CONTRIBUTING.md)** - How to contribute
- **[API.md](API.md)** - Full API reference (generated)

## Support

- **Issues**: Report bugs or request features via [GitHub Issues](https://github.com/malttoem/alsrjepa/issues)
- **Discussions**: Ask questions via [GitHub Discussions](https://github.com/malttoem/alsrjepa/discussions)
- **Security**: Report security issues privately via [SECURITY.md](SECURITY.md)

## License

ALSRJEPA is released under the MIT License. See [LICENSE](LICENSE) for details.

---

**Ready to explore?** Check out the [examples/](examples/) directory for more complex usage patterns!
