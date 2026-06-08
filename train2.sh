#!/bin/bash

# Usage: bash train2.sh <path_to_train_graph_dir> <output_model_file_path>

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <path_to_train_graph_dir> <output_model_file_path>"
    exit 1
fi

SRC_DIR=$(dirname "$0")/src

echo "Starting Task 2 training..."
echo "Data Path: $1"
echo "Model Output Path: $2"

python "${SRC_DIR}/task2_train.py" "$1" "$2" \
    --model_type sage \
    --hidden_dim 256 \
    --lr 0.005 \
    --epochs 500 \
    --patience 50 \
    --dropout 0.4 \
    --weight_decay 1e-5 \
    --val_split 0.15

# Check exit status
if [ $? -ne 0 ]; then
    echo "Training script failed!"
    exit 1
fi

echo "Training finished successfully."
exit 0
