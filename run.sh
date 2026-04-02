#!/bin/bash
set -e

MODEL_DIR="/share/home/tm902089733300000/a903202310/lys/models/Meta-Llama-3.1-8B-Instruct"

# 1. Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt --break-system-packages

# 2. Download model
if [ ! -f "${MODEL_DIR}/config.json" ]; then
    echo "Downloading Llama-3.1-8B-Instruct..."
    modelscope download --model LLM-Research/Meta-Llama-3.1-8B-Instruct --local_dir "${MODEL_DIR}"
else
    echo "Model already exists, skipping download."
fi

# 3. Run experiments
echo "Starting LapEigvals experiments..."
LLAMA_PATH="${MODEL_DIR}" GPU_LLAMA=0 bash ragtruth.sh