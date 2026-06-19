# 🚀 Pipeline de Treinamento Omni-Modal ALSRJEPA

## Visão Geral

Este pipeline permite treinar o modelo ALSRJEPA com **todos os datasets públicos, gratuitos e amostras grátis** disponíveis na internet, suportando **todas as modalidades** (texto, imagem, áudio, vídeo, tabular, time-series, multimodal) e **streaming em tempo real**.

## 📋 Componentes do Pipeline

### 1. Download de Datasets (`scripts/download_all_datasets.py`)
Baixa automaticamente datasets de múltiplas fontes:
- **Hugging Face Datasets** (principal fonte)
- **AWS Public Datasets** (amostras)
- **Google Cloud Public Datasets** (amostras)
- **Azure Open Datasets** (amostras)
- **Outras fontes públicas**

#### Modalidades Suportadas:
| Modalidade | Exemplos de Datasets | Tamanho |
|------------|---------------------|---------|
| **Texto** | AG News, IMDB, SQuAD, Wikipedia, ArXiv, PubMed | Small-Huge |
| **Imagem** | CIFAR, MNIST, ImageNet, COCO, CelebA | Small-Huge |
| **Áudio** | LibriSpeech, Common Voice, GTZAN, AudioSet | Small-Huge |
| **Vídeo** | Kinetics, UCF101, HMDB51, ActivityNet | Small-Huge |
| **Tabular** | Rossmann, Weather, Stock Prices, Air Quality | Small-Large |
| **Multimodal** | LAION, Conceptual Captions, Visual Genome | Medium-Huge |
| **Ciência** | ArXiv, PubMed, ChEMBL, ZINC, Protein Net | Small-Huge |
| **Código** | GitHub Code, HumanEval, MBPP, CodeXGLUE | Small-Huge |

### 2. Processamento de Dados (`scripts/process_omnimodal_data.py`)
Processa e normaliza dados de todas as modalidades:
- **Texto**: Tokenização, truncamento, padding
- **Imagem**: Resize, normalização, conversão para array
- **Áudio**: Resampling, extração de features (MFCC)
- **Vídeo**: Sample de frames, resize, normalização
- **Tabular**: Normalização z-score, handling de missing values
- **Multimodal**: Alinhamento e processamento conjunto

### 3. Streaming em Tempo Real (`src/realtime_streaming.py`)
Suporte a feeds ao vivo para treinamento e inferência online:
- **Webcam** (vídeo)
- **Microfone** (áudio)
- **Captura de tela** (vídeo)
- **WebSocket** (qualquer dado)
- **HTTP Streaming/Polling** (APIs)
- **File Watching** (novos arquivos em diretórios)

### 4. Treinamento Omni-Modal (`examples/train_omnimodal.py`)
Treina o modelo com dados multi-modais:
- Dataset unificado de todas as modalidades
- Split automático train/val
- Checkpointing automático
- Suporte a carregamento de modelos pré-treinados

## 🔧 Instalação

### Dependências Principais
```bash
pip install torch torchvision torchaudio
pip install datasets huggingface_hub
pip install pillow opencv-python librosa
pip install pandas numpy scipy
pip install aiohttp websockets
pip install pyaudio mss watchdog
```

### Dependências Opcionais (para mais fontes)
```bash
pip install tensorflow tensorflow-datasets  # TFDS datasets
pip install kaggle  # Kaggle datasets
pip install google-cloud-bigquery  # GCP datasets
pip install boto3  # AWS datasets
```

## 🏃 Uso Rápido

### Passo 1: Baixar Todos os Datasets
```bash
# Baixar tudo (pode levar horas e muito espaço em disco!)
python scripts/download_all_datasets.py --output_dir ./data/raw --max_samples 10000

# Baixar apenas categorias específicas
python scripts/download_all_datasets.py --category text --limit 5
python scripts/download_all_datasets.py --category image --limit 3
python scripts/download_all_datasets.py --category multimodal --limit 2

# Baixar com limite de amostras por dataset
python scripts/download_all_datasets.py --max_samples 5000 --limit 2
```

### Passo 2: Processar Dados
```bash
# Processar todos os datasets baixados
python scripts/process_omnimodal_data.py \
    --raw_dir ./data/raw \
    --output_dir ./data/processed \
    --text_max_length 512 \
    --image_size 224 224 \
    --audio_sample_rate 16000 \
    --audio_duration 5 \
    --video_frames 16
```

### Passo 3: Treinar Modelo
```bash
# Treinamento básico
python examples/train_omnimodal.py \
    --processed_dir ./data/processed \
    --checkpoint_dir ./checkpoints_omni \
    --epochs 10 \
    --batch_size 16 \
    --learning_rate 0.0001 \
    --max_samples 10000

# Treinamento com modelo pré-treinado
python examples/train_omnimodal.py \
    --processed_dir ./data/processed \
    --model_path ./checkpoints/best_model.pt \
    --epochs 20 \
    --batch_size 32
```

### Passo 4: Streaming em Tempo Real (Demo)
```bash
# Demo de streaming
python src/realtime_streaming.py

# Ou usar como biblioteca em seu código
python examples/example_realtime_inference.py
```

## 📊 Script Mestre (Pipeline Completo)

```bash
#!/bin/bash
# run_omnimodal_pipeline.sh

echo "=== INICIANDO PIPELINE OMNI-MODAL ==="

# 1. Download
echo "[1/4] Baixando datasets..."
python scripts/download_all_datasets.py \
    --output_dir ./data/raw \
    --max_samples 5000 \
    --limit 3

# 2. Processamento
echo "[2/4] Processando dados..."
python scripts/process_omnimodal_data.py \
    --raw_dir ./data/raw \
    --output_dir ./data/processed

# 3. Treinamento
echo "[3/4] Treinando modelo..."
python examples/train_omnimodal.py \
    --processed_dir ./data/processed \
    --checkpoint_dir ./checkpoints_omni \
    --epochs 10 \
    --batch_size 16

# 4. Stats
echo "[4/4] Resumo..."
echo "Checkpoints salvos em: ./checkpoints_omni"
echo "Logs em: training_omnimodal.log"

echo "=== PIPELINE COMPLETO ==="
```

## 🎯 Exemplos de Uso Avançado

### Treinamento Incremental com Novos Datasets
```python
from examples.train_omnimodal import OmniModalDataset, OmniModalTrainer
from src.integrated_model import IntegratedModel

# Carregar modelo existente
model = IntegratedModel(...)
checkpoint = torch.load("./checkpoints_omni/checkpoint_final.pt")
model.load_state_dict(checkpoint['model_state_dict'])

# Adicionar novo dataset
new_dataset = OmniModalDataset(
    processed_dir="./data/processed_new",
    max_samples_per_modality=5000
)

# Fine-tuning
trainer = OmniModalTrainer(model, train_config={"learning_rate": 1e-5})
trainer.train_epoch(new_dataloader)
```

### Inferência com Streaming em Tempo Real
```python
from src.realtime_streaming import RealTimeStreamLoader
import torch

# Configurar loader
loader = RealTimeStreamLoader(buffer_size=100, batch_size=8)
loader.start()

# Adicionar fontes
loader.add_webcam_source(0)  # Webcam
loader.add_microphone_source()  # Microfone
loader.add_file_watch_source("./incoming_files")  # Arquivos

# Carregar modelo
model = IntegratedModel(...)
checkpoint = torch.load("./checkpoints_omni/best_model.pt")
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Inferência em tempo real
for batch in loader.stream_batches():
    with torch.no_grad():
        for modality, data in batch.items():
            output = model.encode(data['input'])
            # Process output...
```

### Coleta Contínua de Dados da Internet
```bash
# Monitorar e baixar novos dados periodicamente
while true; do
    python scripts/download_all_datasets.py --category text --limit 1
    python scripts/process_omnimodal_data.py
    python examples/train_omnimodal.py --epochs 1 --model_path ./checkpoints_omni/best_model.pt
    sleep 3600  # Esperar 1 hora
done
```

## 📈 Monitoramento

### Verificar Progresso do Download
```bash
# Ver manifest de datasets baixados
cat data/raw/manifest.json | jq '.summary'

# Ver tamanho dos dados
du -sh data/raw/*
```

### Verificar Progresso do Treinamento
```bash
# Logs em tempo real
tail -f training_omnimodal.log

# Ver histórico de loss
cat checkpoints_omni/training_history.json | jq '.train_loss'
```

### Estatísticas de Streaming
```python
from src.realtime_streaming import RealTimeStreamLoader

loader = RealTimeStreamLoader()
stats = loader.get_stats()
print(f"Samples received: {stats['samples_received']}")
print(f"Batches created: {stats['batches_created']}")
print(f"Active sources: {stats['active_sources']}")
```

## ⚠️ Considerações Importantes

### Espaço em Disco
- **Mínimo recomendado**: 50 GB
- **Recomendado**: 500 GB - 2 TB
- **Completo (todos datasets)**: 5+ TB

### Tempo de Download
- **Pequeno (limit 2)**: 30 min - 2 horas
- **Médio (limit 5)**: 2 - 10 horas
- **Grande (tudo)**: 1 - 5 dias (dependendo da conexão)

### Memória RAM
- **Mínimo**: 8 GB
- **Recomendado**: 32 GB
- **Ideal**: 64+ GB para datasets grandes

### GPU (Opcional mas Recomendado)
- **Mínimo**: 4 GB VRAM
- **Recomendado**: 16+ GB VRAM
- **Ideal**: 24-80 GB VRAM (A100, H100)

## 🔍 Solução de Problemas

### Erro: "No space left on device"
```bash
# Limpar cache do HuggingFace
rm -rf ~/.cache/huggingface

# Usar diretório alternativo
export HF_DATASETS_CACHE="/mnt/large_disk/hf_cache"
```

### Erro: "CUDA out of memory"
```bash
# Reduzir batch size
python examples/train_omnimodal.py --batch_size 4

# Usar gradient accumulation
# (modificar train_omnimodal.py para acumular gradients)
```

### Erro: "Dataset not found"
```bash
# Alguns datasets requerem autenticação
# Aceitar termos no site do HuggingFace antes
huggingface-cli login
```

## 📚 Próximos Passos

1. **Expandir Fontes**: Adicionar mais provedores de datasets
2. **Streaming Distribuído**: Suporte a Kafka, RabbitMQ
3. **Treinamento Distribuído**: Multi-GPU, multi-node
4. **AutoML**: Busca automática de arquitetura por modalidade
5. **Transfer Learning**: Fine-tuning eficiente entre modalidades

## 🤝 Contribuição

Veja `CONTRIBUTING.md` para diretrizes de contribuição.

## 📄 Licença

Mesma licença do projeto principal ALSRJEPA.

---

**Nota**: Este pipeline é projetado para ser extensível. Adicione novas fontes de dados, modalidades e técnicas de treinamento conforme necessário!
