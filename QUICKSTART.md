#!/bin/bash
# QUICKSTART.md - Comece em 5 minutos

## 🚀 Quick Start ALSRJEPA

### 1. Setup (1 min)
```bash
cd /workspaces/alsrjepa

# Instale dependências
pip install -r requirements.txt

# (Seu ambiente Python deve estar ativado)
```

### 2. Verifique Instalação (2 min)
```bash
# Teste imports básicos
python -c "import torch; print('PyTorch OK')"
python -c "import transformers; print('Transformers OK')"

# Se tiver erro, instale manualmente:
pip install torch transformers
```

### 3. Execute Exemplo (2 min)
```bash
# Exemplo básico - todos os 11 componentes
python examples/example_basic_usage.py

# Exemplo detalhado - componentes individuais  
python examples/example_components.py
```

### 4. Testes (5 min)
```bash
# Execute suite de testes
pytest tests/test_basic.py -v

# Teste específico
pytest tests/test_basic.py::test_integrated_forward -v
```

---

## 📚 Leia a Documentação

| Arquivo | Propósito |
|---------|----------|
| [README.md](README.md) | Visão geral do projeto |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Design detalhado com diagramas |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | 📋 LEIA ISTO PRIMEIRO |
| [ROADMAP.md](ROADMAP.md) | Timeline de features futuras |
| [CONFIG.md](CONFIG.md) | Configuração e profiles |
| [STATUS.md](STATUS.md) | Status atual do projeto |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Como contribuir |

---

## 💡 Uso em Código

### Básico
```python
from src.integrated_model import IntegratedALSRJEPA
import torch

# Crie modelo
model = IntegratedALSRJEPA()

# Input
x = torch.randn(1, 768)

# Forward pass (11 componentes)
results = model(x, modality='text')

# Output
output = results['final_output']
print(f"Shape: {output.shape}")  # torch.Size([1, 512])
```

### Componente Individual
```python
from world_models.world_model import WorldModel

wm = WorldModel(latent_dim=512, action_dim=32)
latent = torch.randn(1, 512)
action = torch.randn(1, 32)

next_state, reward = wm(latent, action)
print(f"Reward: {reward.item():.4f}")
```

---

## 🔍 Explorar Estrutura

```bash
# Ver arquivos criados
ls -la

# Ver componentes
ls -d */

# Ver testes
cat tests/test_basic.py

# Ver exemplos
ls examples/
```

---

## 🐛 Troubleshooting

### PyTorch não instala?
```bash
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### ImportError?
```bash
# Verifique Python path
export PYTHONPATH=/workspaces/alsrjepa:$PYTHONPATH
python examples/example_basic_usage.py
```

### Versão de dependência?
```bash
pip list | grep -E "torch|transformers"
```

---

## 📊 Statistics

- **Arquivos Python**: 38
- **Linhas de Código**: 1,500+
- **Componentes**: 11/11 ✅
- **Testes**: 16+
- **Documentação**: 7 arquivos

---

## 🎯 Next Steps

1. ✅ Leia [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)
2. ✅ Estude [ARCHITECTURE.md](ARCHITECTURE.md) 
3. ✅ Execute `examples/example_basic_usage.py`
4. ✅ Explore `src/integrated_model.py`
5. 🔜 Contribua: Veja [CONTRIBUTING.md](CONTRIBUTING.md)

---

## 🆘 Need Help?

- 📖 Documentação: [README](README.md)
- 🏗️ Design: [ARCHITECTURE.md](ARCHITECTURE.md)
- 🐛 Issues: GitHub Issues
- 💬 Discussões: GitHub Discussions

---

**Status**: 🟢 Ready to Use  
**Version**: 0.1.0-Foundation  
**Last Updated**: May 08, 2026

Comece: `python examples/example_basic_usage.py` 🚀
