# CONTRIBUTING.md

## Guia de Contribuição para ALSRJEPA

Agradecemos por seu interesse em contribuir para o projeto ALSRJEPA! Este documento fornece orientações para participar.

### Como Contribuir

#### 1. Issues e Bugs
- Antes de reportar um bug, verifique se já não existe uma issue similar
- Descreva o comportamento esperado vs. o comportamento observado
- Inclua reprodução mínima se possível
- Especifique versão e ambiente

#### 2. Feature Requests
- Descreva claramente a feature desejada
- Explique o caso de uso e benefício
- Liste qualquer referência relevante (papers, projetos)
- Discuta potencial impacto em performance

#### 3. Code Contributions

**Setup de Desenvolvimento:**
```bash
# Clone o repositório
git clone https://github.com/malttoem/alsrjepa.git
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

**Padrões de Código:**
- Use **PEP 8** com Black formatter
- Documente funções com docstrings
- Inclua type hints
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

**Testes:**
- Adicione testes para nova funcionalidade
- Execute: `pytest tests/ -v`
- Mantenha cobertura acima de 70%

**Format Code:**
```bash
black .
flake8 . --max-line-length=100
```

### Áreas Prioritárias para Contribução

#### 1. **Integração com AutoGen** (Prioridade: Alta)
- Implementar agentes especializados com AutoGen
- Conectar orchestrator to AutoGen agents
- Testes de comunicação multi-agent
- **Arquivo alvo**: `agents/autogen_integration.py`

#### 2. **Backend SpaceTimeDB** (Prioridade: Alta)
- Substituir SQLite por SpaceTimeDB
- Implementar histórico com timestamps
- Testes de performance com grandes datasets
- **Arquivo alvo**: `memory/spacetimedb_backend.py`

#### 3. **Protocolo A2A** (Prioridade: Média)
- Implementar Agent-to-Agent communication
- Serialização de mensagens
- Roteamento de requisições
- **Arquivo alvo**: `orchestrator/a2a_protocol.py`

#### 4. **Validação em Edge Devices** (Prioridade: Média)
- Testes em Raspberry Pi, NVIDIA Jetson
- Quantização de modelos
- Otimizações de memória
- **Arquivo alvo**: `tests/edge_device_tests.py`

#### 5. **Documentação** (Prioridade: Contínua)
- Melhorias em ARCHITECTURE.md
- Tutoriais para cada componente
- Guias de troubleshooting
- **Arquivo alvo**: `docs/`

#### 6. **Performance e Otimização** (Prioridade: Contínua)
- Profiling de componentes
- Parallelização de operações
- Cache optimization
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

- **Issues**: Para bugs/features
- **Discussions**: Para perguntas e ideias
- **Email**: Para tópicos sensíveis
- **Discord** (em breve): Para discussões em tempo real

### Code of Conduct

- Seja respeitoso
- Inclua pessoas de todos os backgrounds
- Construa (não destrua)
- Reportar abuso para malttoem

### Recursos Úteis

- [ARCHITECTURE.md](ARCHITECTURE.md) - Design do sistema
- [Papers JEPA](https://openreview.net/forum?id=...)
- [Autogens](https://microsoft.github.io/autogen/)
- [SpaceTimeDB](https://clockworklabs.io/)

### Licença

Ao contribuir, você concorda que suas contribuições são licenciadas sob a mesma licença do projeto.

---

**Obrigado por contribuir para ALSRJEPA! 🎉**
