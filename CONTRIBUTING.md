# CONTRIBUTING.md

## Guia de Contribuição para ALSRJEPA

Agradecemos por seu interesse em contribuir para o projeto ALSRJEPA! Este documento fornece orientações para participar.

### Como Contribuir

- Especifique versão e ambiente

- Discuta potencial impacto em performance

#### 3. Code Contributions

**Setup de Desenvolvimento:**
```bash
git clone <repository-url>
cd alsrjepa

# Crie branch para sua feature
git checkout -b feature/sua-feature-aqui

# Instale dependências de dev
pip install -r requirements.txt
pip install pytest black flake8

# Crie e ative seu virtual env
python -m venv venv
source venv/bin/activate  # Linux/Mac
```

- Mantenha linhas < 100 caracteres

```python
def exemplo_funcao(param1: str, param2: int) -> dict:
    """
    Descrição breve da função.
    
    Args:
        param1: Descrição do param1
        param2: Descrição do param2
    
    Returns:
        dict: Descrição do retorno
    """
    return {'resultado': param1, 'valor': param2}
```

- Mantenha cobertura acima de 70%

**Format Code:**
```bash
black .
flake8 . --max-line-length=100
```

### Áreas Prioritárias para Contribução

- **Arquivo alvo**: `agents/autogen_integration.py`

- **Arquivo alvo**: `memory/spacetimedb_backend.py`

- **Arquivo alvo**: `orchestrator/a2a_protocol.py`

- **Arquivo alvo**: `tests/edge_device_tests.py`

- **Arquivo alvo**: `docs/`

- **Arquivo alvo**: `src/optimizations.py`

### Processo de Pull Request

1. **Crie um PR com descrição clara:**
   - Título sintético
   - Descrição do que foi feito
   - Razão da mudança
   - Links para issues relacionadas

2. **Incluir checklist:**
   ```markdown
   - [ ] Testes adicionados/atualizados
   - [ ] Documentação atualizada
   - [ ] Code formatado (black/flake8)
   - [ ] Cobertura de testes > 70%
   ```

3. **Code Review:**
   - Espere review de pelo menos 1 maintainer
   - Responda feedback construtivamente
   - Faça updates quando solicitado

4. **Merge:**
   - Os maintainers fazem merge após aprovação
   - Branch é deletado automaticamente

### Estrutura de Commits

Siga Conventional Commits:
```
feat(componente): descrição breve
fix(componente): descrição breve
docs(arquivo): descrição breve
test(modulo): descrição breve
refactor(componente): descrição breve
perf(componente): descrição breve
```

Exemplo:
```
feat(mcts): implement UCB calculation optimization
fix(htm): correct sequence memory initialization
docs(architecture): update component diagrams
```

### Comunicação
- **Discord** (em breve): Para discussões em tempo real

### Code of Conduct
- Reportar abuso via GitHub Issues ou contatar os mantenedores do projeto

### Recursos Úteis
- [SpaceTimeDB](https://clockworklabs.io/)

### Licença

Ao contribuir, você concorda que suas contribuições são licenciadas sob a mesma licença do projeto.
---

**Obrigado por contribuir para ALSRJEPA! 🎉**
