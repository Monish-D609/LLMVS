#!/bin/bash
set -e
conda activate llmvs

echo "=== Training LLMVS on TVSum (5-fold CV) ==="
for FOLD in 0 1 2 3 4; do
    echo "--- Fold $FOLD ---"
    python src/train.py --config configs/tvsum.yaml --fold $FOLD
done

echo "=== Evaluation ==="
python src/evaluate.py --config configs/tvsum.yaml
