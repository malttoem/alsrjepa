# alsrjepa

## Agentic Latent Space Reasoning JEPA AI

Este repositório apresenta uma abordagem inovadora para criar um modelo de IA omni-modal, baseado em Agent-Native Research Artifacts (ARRA), Recursive Multi-Agent Systems, Any Recon, SenseNova e principalmente JEPA. Todo o raciocínio e processamento ocorre no espaço latente antes de gerar o output, utilizando ARRA e SpaceTimeDB como inspiração para a memória.

### Características Principais

- **Omni-Modalidade**: Suporte a texto, áudio, vídeo, imagens, texto em imagem, vídeos com áudio, e interseções entre todas as áreas do conhecimento.
- **Processamento no Espaço Latente**: Integração de dados de sensores com conhecimento teórico no espaço latente, antes de qualquer linguagem.
- **Multi-Agentic Recursivo ARRA**: Uso de agentes recursivos para processamento nativo no espaço latente.
- **Memória Inspirada em SpaceTimeDB e ARRA**: Mantém histórico do espaço latente integrado com ARRA, preservando contexto, decisões e alterações.
- **Orquestrador no Loop**: Coordena especialistas, subespaços latentes, limites de recursão, utilizando conceitos como Knowledge Augmented Generation, Retrieval Augmented Reasoning, etc.
- **Técnicas Avançadas**: Inclui Neural Attention Memory Models, Sliding Window Attention, Sparse Attention, Transformers 2.0, Mamba, Kolmogorov-Arnold Networks, CNN, MLP, Grid Extraction, Network Pruning, Monte Carlo Tree of Thoughts.
- **Ações Recursivas**: A IA toma decisões, executa ações, e o resultado volta ao loop para refinamento.
- **Semântica Intermodal**: Aproximação semântica no espaço latente (ex.: "carro" em texto, áudio e imagem se aproximam).
- **Scope Management**: Análise de escopo para evitar complexidades desnecessárias e explosão computacional.
- **Otimização**: Projetado para rodar em hardware de consumo ou edge computing.
- **Provedor de Nuvem**: Usuários podem contribuir para melhorar o sistema, com versões locais optando por compartilhar dados não sensíveis.
- **Validação com ARRA**: Revisão e validação do processo, incluindo hipóteses falhadas, para economia de recursos e melhoria da inteligência, mantendo privacidade.

### Componentes Avançados Integrados (11 Tecnologias)

1. **World Models + Active Inference** - Simulação de mundos e inferência ativa
2. **Neuro-Symbolic AI** - Híbrido neural-simbólico com reasoning explicável
3. **Knowledge Graphs + GNNs** - Semântica intermodal e propagação de conhecimento
4. **Hierarchical Temporal Memory (HTM)** - Processamento temporal em 3 níveis
5. **Memory-Augmented Neural Networks** - Memória externa persistente
6. **Diffusion Models em Latent Space** - Geração omni-modal
7. **Monte Carlo Tree Search (MCTS)** - Planejamento probabilístico
8. **Liquid Neural Networks** - Redes adaptáveis de tempo contínuo
9. **Self-Supervised Learning** - Aprendizado massivo sem supervisão
10. **Causal Inference Models** - Reasoning causal e counterfactual
11. **Energy-Based Models (EBM)** - Otimização energética conjugada

### Estrutura do Projeto

```
alsrjepa/
├── src/                      # Core JEPA + integrated model
├── agents/                   # Multi-agent systems (recursivos)
├── latent_space/             # Encoders e processamento latente
├── orchestrator/             # Orquestrador (scope + recursão)
├── memory/                   # Memory inspirada em SpaceTimeDB
├── modalities/               # Handlers multimodais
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
├── tests/                    # Testes e validações
├── ARCHITECTURE.md           # Documentação detalhada
└── requirements.txt          # Dependências
```

### Instalação

```bash
# Clone o repositório
git clone https://github.com/malttoem/alsrjepa.git
cd alsrjepa

# Configure um ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Instale as dependências principais
pip install -r requirements.txt

# Instale dependências avançadas quando necessário
pip install -r requirements-optional.txt
pip install -r requirements-dev.txt
```

### Uso Rápido

```python
from src.integrated_model import IntegratedALSRJEPA
import torch

# Instancie o modelo integrado
model = IntegratedALSRJEPA()

# Prepare input
input_data = torch.randn(1, 768)  # Ex: embedding BERT

# Execute forward pass com todos os 11 componentes
results = model(input_data, modality='text')

# Acesse outputs
latent_encoding = results['latent_encoding']
final_output = results['final_output']
metadata = results['processing_metadata']

print(f"Componentes usados: {metadata['components_used']}")
```

### Exemplos Adicionais
- `examples/example_autogen_spacetimedb.py`: demonstra AutoGen/A2A routing e SpaceTimeDB-inspired storage.
- `examples/example_integrated_autogen.py`: demonstra o modelo integrado com AutoGen task routing e execução.
- `examples/example_provider_mode.py`: demonstra como ativar provider opcional via variáveis de ambiente.

### Configuração AutoGen
O ALSRJEPA roda por padrão em modo local standalone. O modo de provider externo é opcional e só é usado se o usuário fornecer credenciais.

Você pode ativar a integração AutoGen no modelo com a opção `autogen_enabled`:

```python
config = {
    'latent_dim': 512,
    'action_dim': 32,
    'memory_size': 200,
    'autogen_enabled': True,
    'spacetimedb_url': None,  # optional remote storage endpoint
    'agents_config': [
        {'name': 'reasoner', 'role': 'reasoning'},
        {'name': 'vision', 'role': 'vision'},
        {'name': 'memory', 'role': 'memory'}
    ]
}
model = IntegratedALSRJEPA(config)
```

### Credenciais de Provedor
Se você quiser conectar a um provider externo, defina variáveis de ambiente:

```bash
export ALSRJEPA_AUTOGEN_PROVIDER=openai
export ALSRJEPA_AUTOGEN_API_KEY=your_api_key_here
export ALSRJEPA_AUTOGEN_MODEL=gpt-4.1
```

Se essas credenciais estiverem ausentes, o sistema permanece em modo local.

### SpaceTimeDB Remoto Opcional
Para habilitar armazenamento remoto inspirado em SpaceTimeDB, defina:

```bash
export ALSRJEPA_SPACETIME_DB_URL=https://example-spacetimedb-host
```

Por padrão, um `SPACETIME_DB_URL` configurado mantém o modo local-first e usa um stub local para evitar dependências externas. Se desejar usar chamadas HTTP reais ao endpoint remoto, habilite também:

```bash
export ALSRJEPA_SPACETIME_DB_HTTP=true
```

A configuração remota é opcional. Se o URL remoto não estiver presente, o backend usa SQLite local.

### Características Principais

- **Omni-Modalidade**: Texto, áudio, vídeo, imagem, texto-em-imagem, áudio-em-vídeo
- **Processamento em Latent Space**: Todo raciocínio antes de gerar output
- **Recursão com Feedback**: Ações recursivas com validação ARRA
- **Semântica Intermodal**: Conceitos aproximados no espaço latente
- **Scope Management**: Análise automática de escopo para evitar complexidade desnecessária
- **Edge Computing**: Otimizado para hardware de consumo
- **Privacidade**: Processamento local com compartilhamento seletivo
- **Auto-Melhoria**: Loops de aprendizado autônomo

### Arquitetura

Veja [ARCHITECTURE.md](ARCHITECTURE.md) para diagramas, fluxos de processamento e detalhes técnicos completos.

### Testes

```bash
# Execute testes
pytest tests/ -v

# Teste componente específico
pytest tests/test_basic.py::test_integrated_forward -v
```

### Documentação Técnica

- [ARCHITECTURE.md](ARCHITECTURE.md) - Arquitetura completa e fluxos
- [src/integrated_model.py](src/integrated_model.py) - Integração dos 11 componentes
- Exemplos de uso em `examples/` (em desenvolvimento)

### Contribuição

Contribuições são bem-vindas! Áreas de interesse:

- Integração com AutoGen para sistema multi-agent
- Backend SpaceTimeDB para histórico nativo
- Protocolo A2A para comunicação agent-to-agent
- Validação em hardware edge
- Optimizações de performance

Veja CONTRIBUTING.md para diretrizes.

### Roadmap

- [ ] v0.2: Integração com AutoGen
- [ ] v0.3: Backend SpaceTimeDB nativo
- [ ] v0.4: Suporte a protocolos A2A e MCP
- [ ] v0.5: Testes em edge devices
- [ ] v1.0: Release estável com documentação completa

### Licença

Este projeto está sob licença [LICENÇA] - veja arquivo LICENSE para detalhes.

### Referências Principais

- JEPA (Meta/Yann LeCun): https://github.com/facebookresearch/jepa
- World Models (OpenAI): https://github.com/openai/world-models
- AutoGen (Microsoft): https://github.com/microsoft/autogen
- Mamba (MIT): https://github.com/state-spaces/mamba
- SpaceTimeDB: https://github.com/clockworklabs/SpacetimeDB
- ARRA: Agent-Native Research Artifacts (custom framework)

### Contato

- **Autor**: @malttoem
- **Email**: [seu email]
- **Issues**: GitHub Issues
- **Discussões**: GitHub Discussions
