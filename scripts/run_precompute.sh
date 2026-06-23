#!/bin/bash
# Run all pre-computation steps for both datasets.
# Requires: LLaVA-1.5-7B and Llama-2-13B-chat downloaded (or HF Hub access).
set -e
conda activate llmvs

DATASET=${1:-summe}   # usage: ./scripts/run_precompute.sh summe
CONFIG="configs/${DATASET}.yaml"

echo "=== [1/3] Preparing dataset splits ==="
python data/prepare_data.py

echo "=== [2/3] Generating captions with LLaVA-1.5-7B ==="
python precompute/generate_captions.py --config $CONFIG

echo "=== [3/3] Extracting Llama-2 embeddings (all 5 folds) ==="
for FOLD in 0 1 2 3 4; do
    echo "  Fold $FOLD ..."
    python precompute/extract_embeddings.py --config $CONFIG --fold $FOLD
done

echo "Pre-computation done for ${DATASET}."
