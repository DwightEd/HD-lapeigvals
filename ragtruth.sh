#!/bin/bash
# ragtruth.sh — LapEigvals on RAGTruth (single GPU, sequential)
#
# Usage:
#   bash ragtruth.sh
#   GPU=0 bash ragtruth.sh
set -e

RAGTRUTH_DIR="/gz-fs/data/RAGTruth/dataset"
MODEL_FILTER="llama-2-7b-chat"
OUTPUT_BASE="./ragtruth_results"
GPU=${GPU:-0}

LLAMA_PATH="${LLAMA_PATH:-/gz-fs/models/Meta-Llama-3.1-8B-Instruct}"
QWEN_PATH="${QWEN_PATH:-/gz-fs/models/Qwen/Qwen3-8B}"
TASK_TYPES=("QA" "Summary" "Data2txt")

run_model() {
    local MODEL_KEY=$1 MODEL_PATH=$2
    for TASK in "${TASK_TYPES[@]}"; do
        OUT_DIR="${OUTPUT_BASE}/${MODEL_KEY}/${TASK}"
        if [ -f "${OUT_DIR}/profiling_summary.json" ]; then
            echo "[SKIP] ${MODEL_KEY} × ${TASK} (already done)"
            continue
        fi
        echo "[GPU ${GPU}] START ${MODEL_KEY} × ${TASK}"
        mkdir -p "${OUT_DIR}"
        CUDA_VISIBLE_DEVICES=${GPU} \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python scripts/ragtruth/run_ragtruth_experiment.py \
            --model_name "${MODEL_PATH}" \
            --ragtruth_data_dir "${RAGTRUTH_DIR}" \
            --model_filter ${MODEL_FILTER} \
            --task_types ${TASK} \
            --output_dir "${OUT_DIR}" \
            --cache_dir "${OUT_DIR}/cache" \
            --torch_dtype bfloat16 \
            --device cuda:0 \
            2>&1 | tee "${OUT_DIR}/run.log"
        echo "[GPU ${GPU}] DONE  ${MODEL_KEY} × ${TASK}"
    done
}

echo "================================================================"
echo "  LapEigvals — RAGTruth (single GPU ${GPU}, sequential)"
echo "  Llama-3.1-8B → Qwen3-8B"
echo "================================================================"

START=$(date +%s)
run_model "llama3.1-8B" "${LLAMA_PATH}"
run_model "qwen3-8B" "${QWEN_PATH}"
END=$(date +%s)

echo ""
echo "================================================================"
echo "  Done! Total: $((END-START))s"
echo "================================================================"
printf "\n  %-15s %-10s %12s\n" "Model" "Task" "Best AUROC"
printf "  %-15s %-10s %12s\n" "-----" "----" "----------"
for MODEL_KEY in "llama3.1-8B" "qwen3-8B"; do
    for TASK in "${TASK_TYPES[@]}"; do
        SUMMARY="${OUTPUT_BASE}/${MODEL_KEY}/${TASK}/auroc_summary.json"
        if [ -f "$SUMMARY" ]; then
            BEST=$(python3 -c "
import json
d = json.load(open('${SUMMARY}'))
best = max(v['test_auc'] for v in d['results'].values())
print(f'{best:.4f}')
" 2>/dev/null || echo "err")
            printf "  %-15s %-10s %12s\n" "$MODEL_KEY" "$TASK" "$BEST"
        else
            printf "  %-15s %-10s %12s\n" "$MODEL_KEY" "$TASK" "—"
        fi
    done
done