#!/bin/bash

# Usage: bash test1.sh <path_to_test_graph> <path_to_model> <output_file_path>

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <path_to_test_graph> <path_to_model> <output_file_path>"
    exit 1
fi

DATA_PATH=$1
MODEL_PATH=$2
OUTPUT_PATH=$3
SRC_DIR=$(dirname "$0")/src

# Detect dataset (d1 or d2) based on data path
if [[ "$DATA_PATH" == *"d2"* ]]; then
    DATASET="d2"
else
    # Default to d1
    DATASET="d1"
fi

echo "Starting Task 1 prediction on dataset: ${DATASET}"
echo "Data Path: ${DATA_PATH}"
echo "Model Path: ${MODEL_PATH}"
echo "Output Path: ${OUTPUT_PATH}"

python "${SRC_DIR}/task1_predict.py" \
    "${DATA_PATH}" \
    "${MODEL_PATH}" \
    "${OUTPUT_PATH}" \
    --dataset "${DATASET}" \
    --gnn_hidden 256 \
    --mlp_hidden 128 \
    --num_layers 3 \
    --sage_aggr mean

# Check exit status
if [ $? -ne 0 ]; then
    echo "Prediction script failed!"
    exit 1
fi

echo "Prediction finished successfully."
exit 0
