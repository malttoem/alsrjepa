#!/bin/bash
# Pipeline Omni-Modal ALSRJEPA - Treinamento com todos datasets públicos

set -e

echo "=============================================="
echo "  PIPELINE OMNI-MODAL ALSRJEPA"
echo "  Treinamento com datasets públicos gratuitos"
echo "=============================================="
echo ""

# Configurações
OUTPUT_DIR="${OUTPUT_DIR:-./data/raw}"
PROCESSED_DIR="${PROCESSED_DIR:-./data/processed}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-./checkpoints_omni}"
MAX_SAMPLES="${MAX_SAMPLES:-5000}"
LIMIT_PER_CATEGORY="${LIMIT_PER_CATEGORY:-3}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-16}"

# Parse argumentos
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)
            MAX_SAMPLES=1000
            LIMIT_PER_CATEGORY=1
            EPOCHS=2
            echo "Modo QUICK ativado (amostras limitadas)"
            shift
            ;;
        --full)
            MAX_SAMPLES=10000
            LIMIT_PER_CATEGORY=10
            EPOCHS=10
            echo "Modo FULL ativado (mais dados e epochs)"
            shift
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --help)
            echo "Uso: $0 [opções]"
            echo ""
            echo "Opções:"
            echo "  --quick           Modo rápido (poucos dados, ideal para teste)"
            echo "  --full            Modo completo (mais dados e epochs)"
            echo "  --output_dir DIR  Diretório para dados brutos (padrão: ./data/raw)"
            echo "  --epochs N        Número de epochs (padrão: 5)"
            echo "  --batch_size N    Tamanho do batch (padrão: 16)"
            echo "  --help            Mostra esta ajuda"
            exit 0
            ;;
        *)
            echo "Opção desconhecida: $1"
            exit 1
            ;;
    esac
done

echo "Configurações:"
echo "  Output dir: $OUTPUT_DIR"
echo "  Processed dir: $PROCESSED_DIR"
echo "  Checkpoint dir: $CHECKPOINT_DIR"
echo "  Max samples per dataset: $MAX_SAMPLES"
echo "  Limit per category: $LIMIT_PER_CATEGORY"
echo "  Epochs: $EPOCHS"
echo "  Batch size: $BATCH_SIZE"
echo ""

# Criar diretórios
mkdir -p "$OUTPUT_DIR" "$PROCESSED_DIR" "$CHECKPOINT_DIR" data/incoming

# Step 1: Download
echo "=============================================="
echo "[1/4] DOWNLOAD DE DATASETS"
echo "=============================================="
if [ -f "$OUTPUT_DIR/manifest.json" ]; then
    echo "Manifest já existe. Pulando download ou use --force para forçar."
    echo "Para baixar mais datasets, execute manualmente:"
    echo "  python scripts/download_all_datasets.py --category <categoria> --limit N"
else
    python scripts/download_all_datasets.py \
        --output_dir "$OUTPUT_DIR" \
        --max_samples "$MAX_SAMPLES" \
        --limit "$LIMIT_PER_CATEGORY" \
        --category all
fi
echo ""

# Step 2: Processamento
echo "=============================================="
echo "[2/4] PROCESSAMENTO DE DADOS"
echo "=============================================="
python scripts/process_omnimodal_data.py \
    --raw_dir "$OUTPUT_DIR" \
    --output_dir "$PROCESSED_DIR" \
    --text_max_length 512 \
    --image_size 224 224 \
    --audio_sample_rate 16000 \
    --audio_duration 5 \
    --video_frames 16
echo ""

# Step 3: Verificar dados processados
echo "=============================================="
echo "[3/4] VERIFICANDO DADOS PROCESSADOS"
echo "=============================================="
if [ -f "$PROCESSED_DIR/omnimodal_manifest.json" ]; then
    echo "Resumo dos dados processados:"
    python -c "import json; m=json.load(open('$PROCESSED_DIR/omnimodal_manifest.json')); print(f'Total samples: {m[\"total_samples\"]}'); print('Por modalidade:', m['stats'])"
else
    echo "AVISO: Nenhum dado processado encontrado."
    echo "Verifique se o download foi concluído com sucesso."
fi
echo ""

# Step 4: Treinamento
echo "=============================================="
echo "[4/4] TREINAMENTO DO MODELO"
echo "=============================================="
python examples/train_omnimodal.py \
    --processed_dir "$PROCESSED_DIR" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --learning_rate 0.0001 \
    --max_samples "$MAX_SAMPLES"
echo ""

# Resumo final
echo "=============================================="
echo "PIPELINE CONCLUÍDO!"
echo "=============================================="
echo ""
echo "Resultados:"
echo "  - Checkpoints: $CHECKPOINT_DIR/"
echo "  - Logs: training_omnimodal.log"
echo "  - Dados processados: $PROCESSED_DIR/"
echo ""
echo "Próximos passos sugeridos:"
echo "  1. Inspecione os checkpoints em $CHECKPOINT_DIR/"
echo "  2. Execute inferência com o modelo treinado"
echo "  3. Adicione mais datasets e continue o treinamento"
echo "  4. Configure streaming em tempo real para inferência online"
echo ""
echo "Para usar streaming em tempo real:"
echo "  python src/realtime_streaming.py"
echo ""
