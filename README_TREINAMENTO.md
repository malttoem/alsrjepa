# Pipeline de Treinamento ALSRJEPA com Dados Públicos

## Resumo

Implementamos um pipeline completo para treinar o modelo ALSRJEPA com datasets públicos e gratuitos da internet.

## Estrutura Criada

### Scripts Implementados

1. **`scripts/download_datasets.py`**
   - Baixa datasets públicos do Hugging Face
   - Suporta texto, áudio, imagem e multimodal
   - Configurado para amostras leves (limitação de disco)

2. **`scripts/preprocess_data.py`**
   - Processa dados brutos em formato unificado
   - Gera manifesto JSON com metadados
   - Extrai e consolida textos

3. **`examples/train_real_data.py`**
   - Treina com dados reais do manifesto
   - Suporte completo a checkpointing

4. **`examples/train_lightweight.py`** ⭐ **RECOMENDADO**
   - Versão otimizada para recursos limitados
   - Não salva checkpoints (economiza disco)
   - Ideal para testes rápidos

5. **`run_full_pipeline.sh`**
   - Script mestre que executa tudo em sequência

## Como Usar

### Opção 1: Pipeline Completo (Recomendado para Produção)

```bash
# Download + Preprocessamento + Treino
bash run_full_pipeline.sh
```

### Opção 2: Treinamento Leve (Recomendado para Testes)

```bash
# Apenas treinamento com dados já processados
python examples/train_lightweight.py --epochs 3 --batch-size 16 --samples 500
```

### Opção 3: Etapas Individuais

```bash
# 1. Download (amostras pequenas)
python scripts/download_datasets.py --output_dir ./data/raw

# 2. Preprocessamento
python scripts/preprocess_data.py --raw_dir ./data/raw --processed_dir ./data/processed

# 3. Treinamento
python examples/train_lightweight.py --epochs 5 --lr 0.0005
```

## Datasets Incluídos

Atualmente configurado para baixar (amostras pequenas):

| Dataset | Tipo | Samples | Descrição |
|---------|------|---------|-----------|
| AG News | Texto | 1,000 | Notícias classificadas |
| IMDB Reviews | Texto | 500 | Reviews de filmes |

**Nota:** Devido à limitação de disco (500MB), usamos apenas amostras pequenas. Para produção, aumente os limites ou use armazenamento externo.

## Resultados do Treinamento

Exemplo de output:
```
Epoch 1/3 | Train: 0.4034 | Val: 0.2496 *
Epoch 2/3 | Train: 0.3294 | Val: 0.2504
Epoch 3/3 | Train: 0.2505 | Val: 0.2503

Melhor loss de validacao: 0.2496
```

## Estrutura de Diretórios

```
/workspace/
├── data/
│   ├── raw/              # Dados brutos baixados
│   └── processed/        # Dados processados
│       ├── manifest.json # Metadados dos datasets
│       └── text/         # Textos consolidados
├── scripts/
│   ├── download_datasets.py
│   └── preprocess_data.py
├── examples/
│   ├── train_real_data.py      # Treino completo
│   └── train_lightweight.py    # Treino leve ⭐
└── run_full_pipeline.sh
```

## Limitações e Soluções

### Problema: Espaço em Disco Insuficiente
- **Solução 1:** Use `train_lightweight.py` (não salva checkpoints)
- **Solução 2:** Monte volume externo em `/workspace`
- **Solução 3:** Reduza `--samples` e `--batch-size`

### Problema: Datasets Grandes
- **Solução:** Use splits menores (`[:1000]` em vez de `[:10%]`)
- **Solução:** Use streaming em vez de download completo

## Próximos Passos

1. **Adicionar mais datasets:** Edite `_get_datasets_config()` em `download_datasets.py`
2. **Aumentar samples:** Ajuste os limites no script de download
3. **Treinamento distribuído:** Modifique para usar múltiplas GPUs
4. **Fine-tuning:** Carregue checkpoints e continue treino

## Comandos Úteis

```bash
# Verificar espaço em disco
df -h /

# Limpar cache
rm -rf /root/.cache/huggingface/*

# Ver manifesto gerado
cat data/processed/manifest.json | python -m json.tool

# Treinar com parâmetros customizados
python examples/train_lightweight.py --epochs 10 --batch-size 32 --lr 0.001 --samples 1000
```

## Notas Importantes

- O modelo usa ~8.8M parâmetros
- Treinamento em CPU: ~7-10 samples/segundo
- Recomendado usar GPU para datasets grandes
- Checkpoints podem ser grandes (~40MB cada)

---

**Status:** ✅ Funcional e testado com sucesso
**Última atualização:** 2024
