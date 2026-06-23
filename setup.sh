#!/bin/bash
set -e

echo "=== Creating conda environment ==="
conda create -n llmvs python=3.10 -y
eval "$(conda shell.bash hook)"
conda activate llmvs
echo "=== Installing PyTorch (CUDA 11.8) ==="
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu118

echo "=== Installing Transformers stack ==="
pip install transformers==4.37.0
pip install accelerate==0.26.1
pip install bitsandbytes==0.42.0
pip install sentencepiece==0.1.99
pip install protobuf==3.20.3
pip install tokenizers==0.15.1

echo "=== Installing data / eval packages ==="
pip install h5py==3.10.0
pip install scipy==1.12.0
pip install numpy==1.26.3
pip install opencv-python==4.9.0.80
pip install Pillow==10.2.0
pip install tqdm==4.66.2
pip install pyyaml==6.0.1
pip install scikit-learn==1.4.0
pip install matplotlib==3.8.2

echo "=== Done! Activate with: conda activate llmvs ==="
