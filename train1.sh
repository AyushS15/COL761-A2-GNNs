#!/bin/bash

# Usage: bash train1.sh <path_to_train_graph> <output_model_file_path>

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <path_to_train_graph> <output_model_file_path>"
    exit 1
fi

DATA_PATH=$1
MODEL_PATH=$2
SRC_DIR=$(dirname "$0")/src

# Detect dataset (d1 or d2) based on data path
if [[ "$DATA_PATH" == *"d2"* ]]; then
    DATASET="d2"
else
    # Default to d1
    DATASET="d1"
fi

echo "Starting Task 1 training on dataset: ${DATASET}"
echo "Data Path: ${DATA_PATH}"
echo "Model Output Path: ${MODEL_PATH}"

python "${SRC_DIR}/task1_train.py" \
    "${DATA_PATH}" \
    "${MODEL_PATH}" \
    --dataset "${DATASET}" \
    --gnn_hidden 256 \
    --mlp_hidden 128 \
    --num_layers 3 \
    --dropout 0.4 \
    --sage_aggr mean \
    --lr 0.005 \
    --wd 1e-5 \
    --epochs 800 \
    --patience 100 \
    --es_delta 1e-4 \
    --seed 42

# Check exit status
if [ $? -ne 0 ]; then
    echo "Training script failed!"
    exit 1
fi

echo "Training finished successfully."
exit 0
