#!/bin/bash

# Complete Drug Discovery Pipeline Execution Script
# This script runs the entire pipeline from training to evaluation

echo "=========================================="
echo "AI-Driven Drug Discovery Pipeline"
echo "=========================================="
echo ""

# Configuration
CONFIG="config.yaml"
DEVICE="cuda"  # Change to "cpu" if no GPU available
BINDING_EPOCHS=100
ADMET_EPOCHS=80

# Check if config exists
if [ ! -f "$CONFIG" ]; then
    echo "Error: Configuration file $CONFIG not found!"
    exit 1
fi

# Step 1: Train Binding Affinity Model
echo "Step 1: Training Binding Affinity Model"
echo "=========================================="
python train_binding_affinity.py \
    --config $CONFIG \
    --device $DEVICE \
    --epochs $BINDING_EPOCHS

if [ $? -ne 0 ]; then
    echo "Error: Binding affinity training failed!"
    exit 1
fi

echo ""
echo "✓ Binding affinity model training completed"
echo ""

# Step 2: Train ADMET Model
echo "Step 2: Training ADMET Model"
echo "=========================================="
python train_admet.py \
    --config $CONFIG \
    --device $DEVICE \
    --epochs $ADMET_EPOCHS

if [ $? -ne 0 ]; then
    echo "Error: ADMET training failed!"
    exit 1
fi

echo ""
echo "✓ ADMET model training completed"
echo ""

# Step 3: Evaluate and Rank Candidates
echo "Step 3: Evaluating Models and Ranking Candidates"
echo "=========================================="
python evaluate.py \
    --config $CONFIG \
    --device $DEVICE \
    --output ranked_candidates.csv

if [ $? -ne 0 ]; then
    echo "Error: Evaluation failed!"
    exit 1
fi

echo ""
echo "✓ Evaluation completed"
echo ""

# Step 4: Launch Dashboard (optional)
echo "=========================================="
echo "Pipeline Completed Successfully!"
echo "=========================================="
echo ""
echo "Results saved to: ranked_candidates.csv"
echo ""
echo "To launch the interactive dashboard, run:"
echo "  streamlit run app/streamlit_app.py"
echo ""

