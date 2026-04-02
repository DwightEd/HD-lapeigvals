#!/bin/bash
# run_ragtruth_all.sh — LapEigvals on RAGTruth
# 2 GPUs: each handles one model, 3 tasks sequential
#
# Usage:
#   bash run_ragtruth_all.sh
#   GPU_LLAMA=0 GPU_MISTRAL=1 bash run_ragtruth_all.sh
#
# Expected: ~2.8 hours with 2 GPUs (no truncation, full sequences)

set -e

RAGTRUTH_DIR="../../data/RAGTruth/dataset"
MODEL_FILTER="llama-2-7b-chat"
OUTPUT_BASE="./ragtruth_results"

GPU_LLAMA=${GPU_LLAMA:-0}
GPU_MISTRAL=${GPU_MISTRAL:-1}

LLAMA_PATH="/gz-fs/models/Meta-Llama-3.1-8B-Instruct"
MISTRAL_PATH="/gz-fs/models/Mistral-7B-Instruct-v0.3"

TASK_TYPES=("QA" "Summary" "Data2txt")

run_model() {
    local GPU=$1 MODEL_KEY=$2 MODEL_PATH=$3

    for TASK in "${TASK_TYPES[@]}"; do
        OUT_DIR="${OUTPUT_BASE}/${MODEL_KEY}/${TASK}"

        if [ -f "${OUT_DIR}/auroc_summary.json" ]; then
            echo "[GPU ${GPU}] SKIP ${MODEL_KEY} × ${TASK}"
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
echo "  LapEigvals — RAGTruth (2 models × 3 tasks, no truncation)"
echo "  GPU ${GPU_LLAMA}: Llama-3.1-8B-Instruct"
echo "  GPU ${GPU_MISTRAL}: Mistral-7B-Instruct-v0.3"
echo "================================================================"

START=$(date +%s)

run_model ${GPU_LLAMA} "llama3.1-8B" "${LLAMA_PATH}" &
PID_LLAMA=$!

run_model ${GPU_MISTRAL} "mistral-7B" "${MISTRAL_PATH}" &
PID_MISTRAL=$!

wait ${PID_LLAMA}; S1=$?
wait ${PID_MISTRAL}; S2=$?

END=$(date +%s)
echo ""
echo "================================================================"
echo "  Done! Total: $((END-START))s"
echo "================================================================"

printf "\n  %-15s %-10s %12s\n" "Model" "Task" "Best AUROC"
printf "  %-15s %-10s %12s\n" "-----" "----" "----------"
for MODEL_KEY in "llama3.1-8B" "mistral-7B"; do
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