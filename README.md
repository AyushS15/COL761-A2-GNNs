
# Graph Neural Networks in Action

This repository contains the structured, optimized implementation for **Assignment 3 (HW3)** of the **COL761 (Data Mining)** course at IIT Delhi. The assignment focuses on building and training **Graph Neural Networks (GNNs)** using PyTorch and PyTorch Geometric (PyG) for node classification tasks on homogeneous and heterogeneous graphs.

---

## Task Overview

### Task 1: Node Classification on a Homogeneous Graph
- **Objective**: Predict node classes on a homogeneous graph $G = (X, E)$, where $X$ represents node features and $E$ is the set of edges.
- **Datasets**:
  - `d1`: Evaluated using **ROC-AUC** (Area Under the Receiver Operating Characteristic Curve).
  - `d2`: Evaluated using **Accuracy**.
- **Model Architecture**: A GNN-MLP hybrid architecture combining:
  1. A **GraphSAGE** GNN path extracting localized graph structure features.
  2. A standard Multi-Layer Perceptron (**MLP**) path extracting node-level feature representations.
  3. Outputs from both paths are concatenated and passed through a final linear classifier.

### Task 2: The Personality Quest (Heterogeneous Graph Node Classification)
- **Objective**: Predict user personality vectors $y \in \mathbb{R}^{\ell}$ (multi-label binary classification) on an E-commerce user-product interaction graph.
- **Graph Structure**: Heterogeneous graph consisting of user nodes, product nodes, and user-product interactions (and reverse product-user interactions).
- **Evaluation Metric**: **Weighted F1 score** computed over a flattened array of predictions and ground-truth values.
- **Model Architecture**: A Heterogeneous GNN (`HeteroGNN_Task2`) constructed using PyG's `HeteroConv` wrapper. It supports both **GraphSAGE** (`SAGEConv`) and **GAT** (`GATConv`) layers, propagating messages across both user-to-product and product-to-user relations.

---

## Repository Structure

```
A3_portfolio/
├── src/
│   ├── task1_model.py      # GNN-MLP Hybrid model for Task 1
│   ├── task1_train.py      # Training script for Task 1 (d1/d2)
│   ├── task1_predict.py    # Prediction script for Task 1 (d1/d2)
│   ├── task2_model.py      # HeteroGNN model for Task 2
│   ├── task2_train.py      # Training script for Task 2
│   ├── task2_predict.py    # Prediction script for Task 2
│   └── utils.py            # Consolidated utility functions & data loaders
├── train1.sh               # Shell wrapper to train Task 1
├── test1.sh                # Shell wrapper to predict Task 1
├── train2.sh               # Shell wrapper to train Task 2
├── test2.sh                # Shell wrapper to predict Task 2
├── requirements.txt        # Dependency packages
└── README.md               # Assignment documentation
```

---

## Installation & Setup

1. **Python Environment**:
   Ensure you are using **Python 3.9** (as required by the assignment guidelines).

2. **Dependencies**:
   Install the required libraries listed in `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

   *Note: Ensure PyTorch (v2.2.1) and PyTorch Geometric (v2.3.1) are installed in accordance with your local GPU/CUDA setup.*

---

## Execution Instructions

All scripts accept absolute or relative paths for data directory inputs, model checkpoints, and prediction output files.

### Task 1 (Homogeneous Graph Classification)

#### Training
Train a GNN model on either dataset (`d1` or `d2`). The wrapper automatically detects the dataset type based on the input path:
```bash
bash train1.sh <path_to_train_graph> <output_model_file_path>
```
*Example:*
```bash
bash train1.sh ../datasets/task1/d1 ./models/d1_model.pt
```

#### Inference/Testing
Generate predictions on a test graph. The output is saved as a single-column CSV:
- For `d1`, the column contains predicted class probabilities.
- For `d2`, the column contains predicted class labels (argmax indices).
```bash
bash test1.sh <path_to_test_graph> <path_to_model> <output_file_path>
```
*Example:*
```bash
bash test1.sh ../datasets/task1/d1 ./models/d1_model.pt ./predictions/d1_predictions.csv
```

---

### Task 2 (Heterogeneous Graph Classification)

#### Training
Train the HeteroGNN model on the training interaction graph:
```bash
bash train2.sh <path_to_train_graph_dir> <output_model_file_path>
```
*Example:*
```bash
bash train2.sh ../datasets/task2 ./models/task2_model.pt
```

#### Inference/Testing
Generate predictions on the test graph. The output is a multi-column CSV of size $(m_t, \ell)$ where $m_t$ is the number of test users and $\ell$ is the number of label dimensions:
```bash
bash test2.sh <path_to_test_graph_dir> <path_to_model> <output_file_path>
```
*Example:*
```bash
bash test2.sh ../datasets/task2 ./models/task2_model.pt ./predictions/task2_predictions.csv
```

---

## Key Features of Restructuring

- **Unified Utilities**: Merged separate utility files into a single, clean `utils.py`, separating domain-specific loaders while sharing device placement, random seeding, and training helpers (like `EarlyStopping`).
- **Dynamic Dataset Detection**: Created wrappers for Task 1 scripts that inspect inputs at runtime, eliminating the need for separate dataset scripts.
- **Robust Path & Directory Handling**: Resolved a shell-script bug in `test2.sh` related to directory creation (`mkdir -p` targeting an undefined variable).
- **Code Cleanliness**: Reorganized code blocks to follow PEP 8 style conventions, added type annotations, and detailed docstrings to improve readability for code review and portfolio showcase.
