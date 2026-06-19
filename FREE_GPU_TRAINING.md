# 🚀 Treinamento ALSRJEPA com Processamento Gratuito

Guia completo para treinar o modelo ALSRJEPA usando recursos computacionais gratuitos em cloud.

## 📋 Comparação de Opções

| Plataforma | GPU | RAM | Tempo/Mês | Custo | Recomendação |
|-----------|-----|-----|-----------|-------|--------------|
| **Google Colab** | T4 (16GB VRAM) | 12-27GB | Ilimitado* | Gratuito | ⭐⭐⭐⭐⭐ |
| **Kaggle Notebooks** | P100 (16GB) | 16GB | 30h/semana | Gratuito | ⭐⭐⭐⭐ |
| **Google Cloud** | V100 (32GB) | 100GB+ | Depende | $300 trial | ⭐⭐⭐⭐ |
| **AWS EC2** | T3.xlarge CPU | 16GB | 12 meses | $0 (1º ano) | ⭐⭐⭐ |
| **RunPod** | A100/H100 | Configurável | Tempo limitado | $0 (trial) | ⭐⭐ |

\* Colab: ~8h/sessão com GPU, sessões ilimitadas

---

## 🌟 Opção 1: Google Colab (RECOMENDADO - Mais Fácil)

### ✅ Vantagens
- **Gratuito com GPU T4** (16GB VRAM)
- Sem instalação, pronto para usar
- Google Drive integrado (persistência)
- TPU disponível também
- Ambiente já configurado

### 🔧 Passo-a-Passo

#### 1. Abrir o Notebook no Colab
```bash
# Link direto:
https://colab.research.google.com/drive/1_YOUR_FILE_ID
```

Ou:
1. Acesse https://colab.research.google.com
2. Clique em "GitHub"
3. Cole: `https://github.com/malttoem/alsrjepa`
4. Abra `colab_training_notebook.ipynb`

#### 2. Ativar GPU (Importante!)
1. Menu: `Runtime` → `Change runtime type`
2. Selecione `GPU` (T4 disponível gratuitamente)
3. Clique `Save`

#### 3. Executar Treinamento
```python
# A célula 1 monta o Google Drive
# A célula 2 clona o repositório
# A célula 3 instala dependências
# A célula 4 treina o modelo
# Execute as células em ordem!
```

#### 4. Acompanhar Progresso
```python
# TensorBoard em tempo real:
%tensorboard --logdir drive/MyDrive/alsrjepa_logs
```

#### 5. Resultados
Todos os checkpoints e logs são salvos em:
```
Google Drive/
  ├── alsrjepa_checkpoints/  (modelos treinados)
  └── alsrjepa_logs/         (métricas TensorBoard)
```

### 🎯 Configurações Recomendadas

**Treinamento Longo (GPU T4 gratuita - 8h/sessão):**
```yaml
epochs: 100
batch_size: 128
num_samples: 100000
```

**Sessão Curta (Validação):**
```yaml
epochs: 5
batch_size: 64
num_samples: 10000
```

---

## 🖥️ Opção 2: Kaggle Notebooks (Também Gratuito com GPU!)

### ✅ Vantagens
- **P100 GPU gratuito** (16GB VRAM)
- 30h de GPU por semana
- Sem limite de storage
- Integração com datasets

### 🔧 Passo-a-Passo

```python
# Crie um novo notebook em Kaggle
# Configure o runtime para GPU

# Cole este código:
!git clone https://github.com/malttoem/alsrjepa.git
%cd alsrjepa
!pip install -q -e .

# Treinar
!python src/train.py --config training_config.yaml --device cuda
```

---

## ☁️ Opção 3: Google Cloud (Free Trial $300)

### Setup

```bash
# 1. Criar conta e projeto
gcloud auth login
gcloud config set project YOUR_PROJECT_ID

# 2. Criar VM com GPU
gcloud compute instances create alsrjepa-training \
  --zone=us-central1-a \
  --machine-type=n1-standard-4 \
  --accelerator=type=nvidia-tesla-k80,count=1 \
  --image-family=ubuntu-2004-lts \
  --image-project=ubuntu-os-cloud \
  --scopes=cloud-platform

# 3. SSH para a instância
gcloud compute ssh alsrjepa-training --zone=us-central1-a

# 4. Dentro da instância, rodar script de deployment
curl -fsSL https://raw.githubusercontent.com/malttoem/alsrjepa/main/scripts/gcp_launch_training.sh | bash
```

---

## 🐳 Opção 4: Docker Local com Otimizações

Se tiver GPU local (NVIDIA):

```bash
# Build multi-stage otimizado
docker build --target production -t alsrjepa-training:gpu .

# Executar com GPU
docker run --gpus all \
  -v $(pwd)/checkpoints:/app/checkpoints \
  -v $(pwd)/logs:/app/logs \
  -p 6006:6006 \
  alsrjepa-training:gpu \
  python src/train.py --config training_config.yaml --device cuda
```

---

## 📊 Monitorar Treinamento

### Via TensorBoard (Qualquer Plataforma)

```bash
# Local
tensorboard --logdir logs/

# URL: http://localhost:6006
```

### Via Terminal
```bash
# Ver loss em tempo real
tail -f logs/training.log

# Ver uso de GPU (se disponível)
nvidia-smi --loop=1
```

---

## 💾 Estratégia de Checkpoint

O sistema salva automaticamente:
- ✅ Melhor modelo (Best Loss)
- ✅ Últimos 3 checkpoints
- ✅ Logs TensorBoard
- ✅ Configuração de treinamento

**Recuperar treinamento parado:**
```python
# training_config.yaml
resume_from_checkpoint: "checkpoints/best_model.pt"
```

---

## 🔥 Tips para Máximo Desempenho

### Colab
```python
# Aumentar batch size se não der OOM
batch_size: 256  # ou mesmo 512 com GPUs T4 + TPU

# Usar TPU para ainda mais velocidade (beta)
# Runtime → TPU
batch_size: 1024  # TPU suporta muito mais
```

### Todos
```yaml
# Mixed Precision (2x mais rápido com menos VRAM)
use_mixed_precision: true

# Gradient Accumulation (simula batch maior sem OOM)
gradient_accumulation_steps: 4

# Mais workers para dataloader
num_workers: 8
```

---

## 🆘 Troubleshooting

### "CUDA out of memory"
```yaml
batch_size: 32  # Reduzir
use_mixed_precision: true
gradient_accumulation_steps: 2
```

### Colab desconectando (60-90min)
- Use o notebook fornecido (auto-reconecta)
- Ou: [Colab Pro](https://colab.research.google.com/signup) ($10/mês, sessões de 24h)

### Google Drive cheio
```python
# Limpar checkpoints antigos
!rm -rf drive/MyDrive/alsrjepa_checkpoints/checkpoint_*.pt
```

### Lento no CPU
```bash
# Use GPU obrigatoriamente
python src/train.py --config training_config.yaml --device cuda
# Vai falhar com erro legível se GPU não disponível
```

---

## 📈 Estimativas de Tempo

| Config | GPU | Epochs | Tempo |
|--------|-----|--------|-------|
| 10K samples | T4 | 100 | ~2h |
| 50K samples | T4 | 100 | ~10h |
| 100K samples | P100 | 100 | ~6h |
| 100K samples | V100 | 100 | ~3h |

---

## 🎓 Próximas Etapas

1. **Iniciar treinamento**: Escolha Colab para máxima simplicidade
2. **Monitorar**: Abra TensorBoard para ver progresso
3. **Análise**: Após 10-20 épocas, baixe checkpoints
4. **Fine-tune**: Ajuste hiperparâmetros baseado em resultados
5. **Produção**: Deploy em cloud com docker-compose

---

## 📞 Suporte

- Erros? Verifique: `logs/training.log`
- Dúvidas? Abra issue: https://github.com/malttoem/alsrjepa/issues
- Quer contribuir? Veja: CONTRIBUTING.md

**Bom treinamento!** 🚀
