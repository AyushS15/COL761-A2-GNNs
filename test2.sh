#!/bin/bash

# Usage: bash test2.sh <path_to_test_graph_dir> <path_to_model> <output_file_path>

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <path_to_test_graph_dir> <path_to_model> <output_file_path>"
    exit 1
fi

DATA_DIR=$1
MODEL_PATH=$2
OUTPUT_PATH=$3
SRC_DIR=$(dirname "$0")/src

# Ensure output directory exists
mkdir -p "$(dirname "$OUTPUT_PATH")"

echo "Starting Task 2 prediction..."
echo "Data Path: ${DATA_DIR}"
echo "Model Path: ${MODEL_PATH}"
echo "Output Path: ${OUTPUT_PATH}"

python "${SRC_DIR}/task2_predict.py" "${DATA_DIR}" "${MODEL_PATH}" "${OUTPUT_PATH}"

# Check exit status
if [ $? -ne 0 ]; then
    echo "Prediction script failed!"
    exit 1
fi

echo "Prediction finished successfully."
exit 0
