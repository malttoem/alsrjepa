#!/usr/bin/env python3
"""
🚀 QUICK START: Treinar ALSRJEPA com Processamento Gratuito

Escolha UMA opção abaixo e siga os passos.
"""

import os

def print_option(num, title, steps):
    print(f"\n{'='*70}")
    print(f"OPÇÃO {num}: {title}")
    print('='*70)
    for i, step in enumerate(steps, 1):
        print(f"\n📌 Passo {i}:")
        for line in step.split('\n'):
            print(f"   {line}")

# ============================================================================
# OPÇÃO 1: GOOGLE COLAB (RECOMENDADO) ⭐⭐⭐⭐⭐
# ============================================================================

print("\n")
print("╔══════════════════════════════════════════════════════════════════════╗")
print("║  🎉 INICIAR TREINAMENTO ALSRJEPA COM PROCESSAMENTO GRATUITO       ║")
print("╚══════════════════════════════════════════════════════════════════════╝")

print_option(
    1,
    "Google Colab (MAIS FÁCIL) - GPU T4 GRATUITA",
    [
        """1. Acesse: https://colab.research.google.com""",
        
        """2. Cole esta URL na barra de busca:
https://github.com/malttoem/alsrjepa/blob/main/colab_training_notebook.ipynb""",
        
        """3. Clique "Open in Colab" (se aparecer)
OU abra manualmente:
   - File → Open notebook → GitHub
   - Cole: https://github.com/malttoem/alsrjepa
   - Selecione: colab_training_notebook.ipynb""",
        
        """4. IMPORTANTE: Ativar GPU
   - Menu: Runtime → Change runtime type
   - Selecione: GPU (T4 disponível grátis)
   - Clique: Save""",
        
        """5. Execute as células na ordem (de cima para baixo)
   - Click no play ▶️ de cada célula
   - Aguarde cada uma completar""",
        
        """6. Resultados salvos automaticamente em Google Drive
   - Drive/MyDrive/alsrjepa_checkpoints/
   - Drive/MyDrive/alsrjepa_logs/""",
    ]
)

# ============================================================================
# OPÇÃO 2: KAGGLE
# ============================================================================

print_option(
    2,
    "Kaggle Notebooks - GPU P100 GRATUITO",
    [
        """1. Acesse: https://www.kaggle.com/code""",
        
        """2. Clique "+ New Notebook\"""",
        
        """3. Copie e cole o código de scripts/kaggle_training.py
(ou use: cat scripts/kaggle_training.py)""",
        
        """4. No topo do notebook:
   - Clique em "Settings" ⚙️
   - GPU: ON
   - Save""",
        
        """5. Clique "Run All" para treinar""",
        
        """6. Resultados em: /kaggle/working/alsrjepa_results.zip""",
    ]
)

# ============================================================================
# OPÇÃO 3: AWS FREE TIER
# ============================================================================

print_option(
    3,
    "AWS EC2 Free Tier (12 Meses Grátis!)",
    [
        """1. Crie conta AWS (se ainda não tiver):
https://aws.amazon.com/free/""",
        
        """2. Instale AWS CLI:
https://aws.amazon.com/cli/""",
        
        """3. Configure credenciais:
$ aws configure
(Cole: Access Key ID, Secret Access Key, Region=us-east-1)""",
        
        """4. Execute setup script:
$ bash scripts/aws_free_tier_setup.sh""",
        
        """5. Espere instância ser criada (2-3 min), copie o IP""",
        
        """6. SSH para instância:
$ ssh -i alsrjepa-key.pem ubuntu@<IP_DO_SERVIDOR>""",
        
        """7. Inicie treinamento:
$ cd alsrjepa
$ python3 src/train.py --config training_config.yaml --device cpu""",
        
        """8. Termine quando pronto (para não gastar crédito):
$ aws ec2 terminate-instances --instance-ids <INSTANCE_ID> --region us-east-1""",
    ]
)

# ============================================================================
# OPÇÃO 4: LOCAL (COM GPU SE TIVER)
# ============================================================================

print_option(
    4,
    "Seu Computador Local",
    [
        """1. Verifique se tem GPU NVIDIA:
$ nvidia-smi
(Se não aparecer nada, use CPU - mais lento)""",
        
        """2. Crie venv:
$ python3 -m venv .venv
$ source .venv/bin/activate  # ou .venv\\Scripts\\activate no Windows""",
        
        """3. Instale dependências:
$ pip install -e .
$ pip install tensorboard""",
        
        """4. Gere config otimizada:
$ python scripts/generate_training_config.py local_gpu
(ou 'local_cpu' se não tem GPU)""",
        
        """5. Treinar:
$ python src/train.py --config training_config_local_gpu.yaml""",
        
        """6. Monitor com TensorBoard (outro terminal):
$ tensorboard --logdir logs/
$ # Abra: http://localhost:6006""",
    ]
)

# ============================================================================
# OPÇÃO 5: CUSTOM - GERAR CONFIG PARA QUALQUER PLATAFORMA
# ============================================================================

print_option(
    5,
    "Gerar Configuração Custom",
    [
        """Listar todas as plataformas suportadas:
$ python scripts/generate_training_config.py --list""",
        
        """Gerar config para qualquer plataforma:
$ python scripts/generate_training_config.py colab
$ python scripts/generate_training_config.py kaggle
$ python scripts/generate_training_config.py gcp
$ python scripts/generate_training_config.py production""",
        
        """Gerar com arquivo de saída custom:
$ python scripts/generate_training_config.py colab -o my_config.yaml""",
    ]
)

# ============================================================================
# QUICK REFERENCE
# ============================================================================

print(f"\n{'='*70}")
print("📊 QUICK REFERENCE")
print('='*70)

reference = """
┌─ COLAB (Recomendado para começar AGORA)
│  ✅ Grátis 100%
│  ✅ GPU T4 - Muito rápido
│  ✅ Sem instalação
│  ✅ Google Drive automático
│  ⏱️  ~8h/sessão com GPU
│
├─ KAGGLE (Grátis, similar ao Colab)
│  ✅ Grátis 100%
│  ✅ GPU P100 - Mais rápido que T4
│  ✅ 30h/semana de GPU
│  ⏱️  ~6h para dataset grande
│
├─ AWS (Grátis 12 meses)
│  ✅ Grátis com Free Tier
│  ⚠️  CPU (mais lento)
│  ⏱️  ~24h para dataset pequeno
│
├─ Google Cloud ($300 trial)
│  ✅ V100 GPU - MUITO RÁPIDO
│  ⏱️  ~3h para dataset grande
│  💰 Depois: Caro (~$2/h com V100)
│
├─ Local com GPU
│  ✅ Seu próprio hardware
│  ✅ Sem limite de tempo
│  ⚠️  Depende da sua GPU
│
└─ RunPod, Azure, etc (Veja FREE_GPU_TRAINING.md)
   🚀 Muitas opções avançadas
"""

print(reference)

print(f"\n{'='*70}")
print("🎯 RECOMENDAÇÃO")
print('='*70)

rec = """
Para COMEÇAR AGORA (hoje!):
  1️⃣  Use GOOGLE COLAB
  2️⃣  Abra: colab_training_notebook.ipynb
  3️⃣  Ative GPU
  4️⃣  Execute as células
  5️⃣  Veja resultados em Google Drive

Tempo: 5 minutos para começar
Custo: $0
GPU: Sim (T4)
Resultado: Checkpoints e logs no Drive
"""

print(rec)

print(f"\n{'='*70}")
print("📚 REFERÊNCIAS")
print('='*70)

print("""
Documentação Completa:
  📖 FREE_GPU_TRAINING.md

Configurações Pré-otimizadas:
  ⚙️  training_configs_presets.yaml

Gerador de Config:
  🔧 scripts/generate_training_config.py

Mais Detalhes:
  📄 README.md
  📄 TRAINING.md
  📄 QUICKSTART.md
""")

print(f"\n{'='*70}")
print("✨ QUALQUER DÚVIDA?")
print('='*70)

print("""
1. Abra FREE_GPU_TRAINING.md
2. Veja a seção de Troubleshooting
3. Ou abra issue: https://github.com/malttoem/alsrjepa/issues

BOM TREINAMENTO! 🚀
""")

print(f"\n{'='*70}\n")
"""
🚀 QUICK START: Treinar ALSRJEPA com Processamento Gratuito

Escolha UMA opção abaixo e siga os passos.
"""

import os

def print_option(num, title, steps):
    print(f"\n{'='*70}")
    print(f"OPÇÃO {num}: {title}")
    print('='*70)
    for i, step in enumerate(steps, 1):
        print(f"\n📌 Passo {i}:")
        for line in step.split('\n'):
            print(f"   {line}")

# ============================================================================
# OPÇÃO 1: GOOGLE COLAB (RECOMENDADO) ⭐⭐⭐⭐⭐
# ============================================================================

print("\n")
print("╔══════════════════════════════════════════════════════════════════════╗")
print("║  🎉 INICIAR TREINAMENTO ALSRJEPA COM PROCESSAMENTO GRATUITO       ║")
print("╚══════════════════════════════════════════════════════════════════════╝")

print_option(
    1,
    "Google Colab (MAIS FÁCIL) - GPU T4 GRATUITA",
    [
        """1. Acesse: https://colab.research.google.com""",
        
        """2. Cole esta URL na barra de busca:
https://github.com/malttoem/alsrjepa/blob/main/colab_training_notebook.ipynb""",
        
        """3. Clique "Open in Colab" (se aparecer)
OU abra manualmente:
   - File → Open notebook → GitHub
   - Cole: https://github.com/malttoem/alsrjepa
   - Selecione: colab_training_notebook.ipynb""",
        
        """4. IMPORTANTE: Ativar GPU
   - Menu: Runtime → Change runtime type
   - Selecione: GPU (T4 disponível grátis)
   - Clique: Save""",
        
        """5. Execute as células na ordem (de cima para baixo)
   - Click no play ▶️ de cada célula
   - Aguarde cada uma completar""",
        
        """6. Resultados salvos automaticamente em Google Drive
   - Drive/MyDrive/alsrjepa_checkpoints/
   - Drive/MyDrive/alsrjepa_logs/""",
    ]
)

# ============================================================================
# OPÇÃO 2: KAGGLE
# ============================================================================

print_option(
    2,
    "Kaggle Notebooks - GPU P100 GRATUITO",
    [
        """1. Acesse: https://www.kaggle.com/code""",
        
        """2. Clique "+ New Notebook\"""",
        
        """3. Copie e cole o código de scripts/kaggle_training.py
(ou use: cat scripts/kaggle_training.py)""",
        
        """4. No topo do notebook:
   - Clique em "Settings" ⚙️
   - GPU: ON
   - Save""",
        
        """5. Clique "Run All" para treinar""",
        
        """6. Resultados em: /kaggle/working/alsrjepa_results.zip""",
    ]
)

# ============================================================================
# OPÇÃO 3: AWS FREE TIER
# ============================================================================

print_option(
    3,
    "AWS EC2 Free Tier (12 Meses Grátis!)",
    [
        """1. Crie conta AWS (se ainda não tiver):
https://aws.amazon.com/free/""",
        
        """2. Instale AWS CLI:
https://aws.amazon.com/cli/""",
        
        """3. Configure credenciais:
$ aws configure
(Cole: Access Key ID, Secret Access Key, Region=us-east-1)""",
        
        """4. Execute setup script:
$ bash scripts/aws_free_tier_setup.sh""",
        
        """5. Espere instância ser criada (2-3 min), copie o IP""",
        
        """6. SSH para instância:
$ ssh -i alsrjepa-key.pem ubuntu@<IP_DO_SERVIDOR>""",
        
        """7. Inicie treinamento:
$ cd alsrjepa
$ python3 src/train.py --config training_config.yaml --device cpu""",
        
        """8. Termine quando pronto (para não gastar crédito):
$ aws ec2 terminate-instances --instance-ids <INSTANCE_ID> --region us-east-1""",
    ]
)

# ============================================================================
# OPÇÃO 4: LOCAL (COM GPU SE TIVER)
# ============================================================================

print_option(
    4,
    "Seu Computador Local",
    [
        """1. Verifique se tem GPU NVIDIA:
$ nvidia-smi
(Se não aparecer nada, use CPU - mais lento)""",
        
        """2. Crie venv:
$ python3 -m venv .venv
$ source .venv/bin/activate  # ou .venv\\Scripts\\activate no Windows""",
        
        """3. Instale dependências:
$ pip install -e .
$ pip install tensorboard""",
        
        """4. Gere config otimizada:
$ python scripts/generate_training_config.py local_gpu
(ou 'local_cpu' se não tem GPU)""",
        
        """5. Treinar:
$ python src/train.py --config training_config_local_gpu.yaml""",
        
        """6. Monitor com TensorBoard (outro terminal):
$ tensorboard --logdir logs/
$ # Abra: http://localhost:6006""",
    ]
)

# ============================================================================
# OPÇÃO 5: CUSTOM - GERAR CONFIG PARA QUALQUER PLATAFORMA
# ============================================================================

print_option(
    5,
    "Gerar Configuração Custom",
    [
        """Listar todas as plataformas suportadas:
$ python scripts/generate_training_config.py --list""",
        
        """Gerar config para qualquer plataforma:
$ python scripts/generate_training_config.py colab
$ python scripts/generate_training_config.py kaggle
$ python scripts/generate_training_config.py gcp
$ python scripts/generate_training_config.py production""",
        
        """Gerar com arquivo de saída custom:
$ python scripts/generate_training_config.py colab -o my_config.yaml""",
    ]
)

# ============================================================================
# QUICK REFERENCE
# ============================================================================

print(f"\n{'='*70}")
print("📊 QUICK REFERENCE")
print('='*70)

reference = """
┌─ COLAB (Recomendado para começar AGORA)
│  ✅ Grátis 100%
│  ✅ GPU T4 - Muito rápido
│  ✅ Sem instalação
│  ✅ Google Drive automático
│  ⏱️  ~8h/sessão com GPU
│
├─ KAGGLE (Grátis, similar ao Colab)
│  ✅ Grátis 100%
│  ✅ GPU P100 - Mais rápido que T4
│  ✅ 30h/semana de GPU
│  ⏱️  ~6h para dataset grande
│
├─ AWS (Grátis 12 meses)
│  ✅ Grátis com Free Tier
│  ⚠️  CPU (mais lento)
│  ⏱️  ~24h para dataset pequeno
│
├─ Google Cloud ($300 trial)
│  ✅ V100 GPU - MAS RÁPIDO
│  ⏱️  ~3h para dataset grande
│  💰 Depois: Caro (~$2/h com V100)
│
├─ Local com GPU
│  ✅ Seu próprio hardware
│  ✅ Sem limite de tempo
│  ⚠️  Depende da sua GPU
│
└─ RunPod, Azure, etc (Veja FREE_GPU_TRAINING.md)
   🚀 Muitas opções avançadas
"""

print(reference)

print(f"\n{'='*70}")
print("🎯 RECOMENDAÇÃO")
print('='*70)

rec = """
Para COMEÇAR AGORA (hoje!):
  1️⃣  Use GOOGLE COLAB
  2️⃣  Abra: colab_training_notebook.ipynb
  3️⃣  Ative GPU
  4️⃣  Execute as células
  5️⃣  Veja resultados em Google Drive

Tempo: 5 minutos para começar
Custo: $0
GPU: Sim (T4)
Resultado: Checkpoints e logs no Drive
"""

print(rec)

print(f"\n{'='*70}")
print("📚 REFERÊNCIAS")
print('='*70)

print("""
Documentação Completa:
  📖 FREE_GPU_TRAINING.md

Configurações Pré-otimizadas:
  ⚙️  training_configs_presets.yaml

Gerador de Config:
  🔧 scripts/generate_training_config.py

Mais Detalhes:
  📄 README.md
  📄 TRAINING.md
  📄 QUICKSTART.md
""")

print(f"\n{'='*70}")
print("✨ QUALQUER DÚVIDA?")
print('='*70)

print("""
1. Abra FREE_GPU_TRAINING.md
2. Veja a seção de Troubleshooting
3. Ou abra issue: https://github.com/malttoem/alsrjepa/issues

BOM TREINAMENTO! 🚀
""")

print(f"\n{'='*70}\n")
