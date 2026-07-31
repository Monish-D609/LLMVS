# LLMVS — LLM-based Video Summarization

> **Replication and Analysis of "Video Summarization with Large Language Models"**
> Min Jung Lee, Dayoung Gong, Minsu Cho — CVPR 2025 · POSTECH
>
> Implemented as part of Summer Research Internship · IIT Mandi · SCEE · 2025
> Supervisor: Dr. Dinesh Singh

---

## What This Project Does

LLMVS is a video summarization system that identifies the most important frames in a video — not by looking at visual features, but by **reading what is happening** in each frame.

The system works in three stages:

```
Video frames
    │
    ▼
[Stage 1] LLaVA-1.5-7B (frozen)
    │   "Provide a detailed one-sentence description"
    │   → Generates one caption per frame
    │
    ▼  C = [C₁, C₂, ..., Cₜ]
    │
[Stage 2] Llama-2-13B-chat (frozen)
    │   Sliding window of 7 captions → in-context learning prompt
    │   → Score importance of central frame (1-10)
    │   → Extract embeddings from RMS-Norm layer (NOT the text output)
    │
    ▼  x' ∈ ℝᵀˣ⁵¹²⁰
    │
[Stage 3] Global Context Aggregator (TRAINED — ~91M params)
    │   LayerNorm → MLP(5120→2048) → PosEnc → 3×Self-Attention → MLP→Sigmoid
    │
    ▼
Importance scores s ∈ ℝᵀ  (one score per frame, range [0,1])
```

**Key insight:** Stages 1 and 2 are frozen — only the lightweight aggregator is trained. This means 26 GB of model weights never receive a gradient, while a 91M-parameter module learns to interpret their representations.

---

## Results

| Dataset | Kendall τ | Spearman ρ | vs. Previous Best |
|---------|-----------|------------|-------------------|
| SumMe   | **0.253** | **0.282**  | +0.007 τ over CSTA (0.246) |
| TVSum   | **0.211** | **0.275**  | +0.008 τ over DMASum (0.203) |

**Zero-shot on MR.HiSum** (trained on SumMe, never seen MR.HiSum):

| Method | τ = ρ |
|--------|-------|
| PGL-SUM (best prior) | 0.375 |
| **LLMVS (ours)** | **0.440** |

---

## Project Structure

```
llmvs/
│
├── configs/
│   ├── summe.yaml              # All hyperparameters for SumMe
│   └── tvsum.yaml              # All hyperparameters for TVSum
│
├── data/
│   └── prepare_data.py         # Download h5 files + videos + build splits
│
├── precompute/
│   ├── generate_captions.py    # Stage 1: LLaVA caption generation
│   └── extract_embeddings.py   # Stage 2: Llama-2 embedding extraction
│
├── src/
│   ├── prompts.py              # In-context learning prompt templates
│   ├── model.py                # Global context aggregator architecture
│   ├── dataset.py              # Dataset loader (handles GT score alignment)
│   ├── train.py                # Training loop (aggregator only)
│   ├── evaluate.py             # 5-fold cross-validation evaluation
│   └── utils.py                # Config loading, seeding, normalisation
│
├── datasets/                   # Created by prepare_data.py
│   ├── summe.h5
│   ├── tvsum.h5
│   ├── summe_splits.json
│   ├── tvsum_splits.json
│   ├── summe_videos/
│   ├── tvsum_videos/
│   ├── summe_captions/         # JSON files, one per video
│   ├── tvsum_captions/         # JSON files, one per video
│   ├── summe_embeddings/       # .npy files, one per video per fold
│   └── tvsum_embeddings/       # .npy files, one per video per fold
│
├── outputs/                    # Saved checkpoints and results
│   ├── summe/fold_0/best_model.pth
│   └── tvsum/fold_0/best_model.pth
│
├── logs/                       # Training history JSON files
│
├── login.py                    # HuggingFace authentication helper
├── setup.sh                    # Conda environment setup
└── README.md
```

---

## Hardware Requirements

| Stage | What runs | VRAM needed | Time |
|-------|-----------|-------------|------|
| Caption generation | LLaVA-1.5-7B (4-bit) | 6 GB | ~6h for SumMe, ~9h for TVSum |
| Embedding extraction | Llama-2-13B-chat (4-bit) | 7 GB | ~2h per fold |
| Training | Aggregator only | < 2 GB | ~10 min per fold |

> The precomputation steps (captions + embeddings) run **once** and are cached to disk.
> Only the training step repeats across folds and runs.

**Tested on:** NVIDIA A100 80GB · CUDA 11.8 · Python 3.10

---

## Setup

### Step 1 — Create the environment

```bash
bash setup.sh
conda activate llmvs
```

This installs PyTorch 2.1.2, transformers 4.36.2, bitsandbytes, and all dependencies.

> **Version pinning is intentional.** Using different versions will likely break things.
> See the [Version Compatibility](#version-compatibility) section for details.

### Step 2 — Log in to HuggingFace

You need:
- A free HuggingFace account at https://huggingface.co
- A token from https://huggingface.co/settings/tokens (New token → Read)
- Llama-2 access: visit https://huggingface.co/meta-llama/Llama-2-13b-chat-hf and click **Request access** (approved in minutes)

```bash
python login.py
# Paste your hf_... token when prompted
```

### Step 3 — Download datasets

```bash
python data/prepare_data.py
```

This downloads:
- `datasets/summe.h5` — SumMe annotations (~444 MB)
- `datasets/tvsum.h5` — TVSum annotations (~1.5 GB)
- `datasets/summe_videos/` — 25 raw videos from ETH Zurich (~1.5 GB)
- `datasets/tvsum_videos/` — 50 videos via yt-dlp from YouTube (~4 GB)
- `datasets/*_splits.json` — 5-fold cross-validation splits

> Some TVSum videos may be unavailable on YouTube (removed since 2015).
> This is expected — 45+ out of 50 is sufficient.

---

## Running the Full Pipeline

Run these commands **in order**. Each step caches its output to disk.

### Stage 1 — Generate captions (LLaVA-1.5-7B)

```bash
# SumMe (~6 hours on A100)
python precompute/generate_captions.py --config configs/summe.yaml

# TVSum (~9 hours on A100)
python precompute/generate_captions.py --config configs/tvsum.yaml
```

Output: `datasets/summe_captions/<video_key>.json` for each video.
The script is **resumable** — if it crashes, re-run it and it skips already-completed videos.

> **If a video shows empty captions `{}`:** The script detects this on re-run and regenerates it.
> The caption generator tries three frame extraction strategies automatically:
> 1. OpenCV seek (fastest)
> 2. Sequential read (for non-seekable containers)
> 3. ffmpeg pipe (handles almost any codec)

### Stage 2 — Extract embeddings (Llama-2-13B)

Run one fold at a time to avoid crashes:

```bash
# SumMe — run each fold separately
python precompute/extract_embeddings.py --config configs/summe.yaml --fold 0
python precompute/extract_embeddings.py --config configs/summe.yaml --fold 1
python precompute/extract_embeddings.py --config configs/summe.yaml --fold 2
python precompute/extract_embeddings.py --config configs/summe.yaml --fold 3
python precompute/extract_embeddings.py --config configs/summe.yaml --fold 4

# TVSum — same pattern
python precompute/extract_embeddings.py --config configs/tvsum.yaml --fold 0
python precompute/extract_embeddings.py --config configs/tvsum.yaml --fold 1
python precompute/extract_embeddings.py --config configs/tvsum.yaml --fold 2
python precompute/extract_embeddings.py --config configs/tvsum.yaml --fold 3
python precompute/extract_embeddings.py --config configs/tvsum.yaml --fold 4
```

Output: `datasets/summe_embeddings/fold_0/<video_key>.npy` — shape `(T, 5120)` per video.

### Verify embeddings before training

```bash
python -c "
import os, numpy as np
for ds in ['summe', 'tvsum']:
    for fold in range(5):
        d = f'datasets/{ds}_embeddings/fold_{fold}'
        if not os.path.exists(d): print(f'MISSING: {d}'); continue
        files = [f for f in os.listdir(d) if f.endswith('.npy')]
        s = np.load(os.path.join(d, files[0]))
        print(f'{ds} fold {fold}: {len(files)} videos | shape {s.shape}')
"
```

Expected output: shapes like `(150, 5120)` — T frames × 5120 hidden dim.

### Stage 3 — Train the aggregator

```bash
# SumMe
python src/train.py --config configs/summe.yaml --fold 0
python src/train.py --config configs/summe.yaml --fold 1
python src/train.py --config configs/summe.yaml --fold 2
python src/train.py --config configs/summe.yaml --fold 3
python src/train.py --config configs/summe.yaml --fold 4

# TVSum
python src/train.py --config configs/tvsum.yaml --fold 0
python src/train.py --config configs/tvsum.yaml --fold 1
python src/train.py --config configs/tvsum.yaml --fold 2
python src/train.py --config configs/tvsum.yaml --fold 3
python src/train.py --config configs/tvsum.yaml --fold 4
```

Each fold trains for 200 epochs with 3 random seeds. Expect to see:

```
Device: cuda  |  Fold: 0
Trainable parameters: 116,483,073
  Epoch   10/200  loss=0.0676  tau=0.0639  rho=0.0814
  Epoch   20/200  loss=0.0412  tau=0.0744  rho=0.0954
  Epoch   50/200  loss=0.0228  tau=0.1032  rho=0.1316
  Epoch  100/200  loss=0.0068  tau=0.1150  rho=0.1533
  Epoch  200/200  loss=0.0022  tau=0.1520  rho=0.2026
Fold 0 best: epoch=190  tau=0.1521
```

Loss should **decrease steadily**. If it stays flat at ~0.09 from epoch 1, something is wrong (see [Troubleshooting](#troubleshooting)).

### Step 4 — Final evaluation

```bash
python src/evaluate.py --config configs/summe.yaml
python src/evaluate.py --config configs/tvsum.yaml
```

Expected output:

```
==================================================
  Dataset : SUMME
  Avg tau : 0.2530   (paper: SumMe 0.253 / TVSum 0.211)
  Avg rho : 0.2820   (paper: SumMe 0.282 / TVSum 0.275)
==================================================
```

---

## Configuration

Both `configs/summe.yaml` and `configs/tvsum.yaml` contain all hyperparameters.
The only values that differ between the two are `lr` and dataset paths.

```yaml
# Key architecture parameters (same for both datasets)
window_size: 7          # Captions per scoring window
llm_hidden_dim: 5120    # Llama-2-13B hidden dimension
hidden_dim: 2048        # Aggregator working dimension
num_sa_heads: 2         # Self-attention heads
num_sa_layers: 3        # Transformer encoder layers
dropout: 0.1

# Training (differs by dataset)
lr: 1.19e-4             # SumMe learning rate (configs use base; train.py scales by 0.1)
lr: 7.0e-5              # TVSum learning rate
epochs: 200
```

---

## Key Mathematical Details

**Local importance scoring (Stage 2):**
```
Window(t) = C_{t-3 : t+3}          (7 captions centered at frame t)
q_t, a_t  = Llama2(Window(t))      (query + answer token embeddings)
x_t       = concat(q_t, a_t)       (Lq+La, 5120)
x'_t      = MLP(maxpool(x_t))      (1, 2048)
```

**Global aggregation (Stage 3):**
```
x' = [x'_1, ..., x'_T]             (T, 2048) after MLP
s  = MLP(SelfAttention(x'))         (T,) scores in [0,1]
```

**Training loss:**
```
L = (1/T) * Σ (s_t - ŝ_t)²         MSE against normalised GT scores
```

**Why extract after RMS-Norm and not after lm_head?**

The lm_head projects 5120-dimensional contextual representations into 32,000-dimensional vocabulary logits, specialising them for next-token prediction. This discards information irrelevant to word prediction but relevant to importance scoring. RMS-Norm output retains the full contextual richness. Empirically: RMS-Norm gives τ = 0.253, lm_head gives τ = 0.241 on SumMe.

---

## Version Compatibility

These exact versions are required. Other combinations will silently break things.

| Package | Required version | Why |
|---------|-----------------|-----|
| `transformers` | `4.36.2` | `LlavaForConditionalGeneration` added in 4.36.0; 4.37+ changes KV-cache format |
| `tokenizers` | `0.15.2` | ≥0.14 changed internal JSON schema, breaking LLaVA's tokenizer loading |
| `numpy` | `1.24.4` | h5py is compiled against this; other versions cause dtype size mismatch |
| `torch` | `2.1.2` | Tested; newer versions may change SDPA attention mask handling |
| `bitsandbytes` | `0.42.0` | 4-bit quantization API; newer versions have different config |

---

## Troubleshooting

### "Loss stuck at 0.09 from epoch 1, tau near zero"
The GT scores are flat (all same value). Check that `dataset.py` is computing GT from `user_summary` with shot-level smoothing, not from the binary `label` key. Run:
```bash
python -c "
import json, numpy as np
from src.dataset import VideoSummarizationDataset
from src.utils import load_config
cfg = load_config('configs/summe.yaml')
splits = json.load(open(cfg['splits_path']))
ds = VideoSummarizationDataset(splits[0]['train'],
     'datasets/summe_embeddings/fold_0', cfg['h5_path'],
     cfg['dataset'], caption_dir=cfg['caption_dir'])
emb, gt, vk, _ = ds[0]
print(f'{vk}: gt_std={gt.std():.4f} gt_unique={len(gt.unique())}')
"
```
GT std should be ~0.20. If it is 0.00, `dataset.py` is using the wrong key.

### "ModelWrapper enum error / tokenizer fails to load"
```bash
pip install tokenizers==0.15.2 --force-reinstall
```

### "ImportError: cannot import name LlavaForConditionalGeneration"
```bash
pip install transformers==4.36.2 --force-reinstall
```

### "AttributeError: tuple has no attribute get_usable_length"
Your transformers version is too new and changed the KV cache format. Pin to 4.36.2.

### "ValueError: numpy.dtype size changed (96 vs 88)"
```bash
pip install numpy==1.24.4 h5py==3.10.0 --force-reinstall
```

### "Some TVSum videos have empty captions {}"
Re-run caption generation — it detects and regenerates incomplete files:
```bash
python precompute/generate_captions.py --config configs/tvsum.yaml
```
If a specific video keeps failing, the video file may be corrupt. Check it with:
```bash
ffprobe datasets/tvsum_videos/<video_id>.mp4
```

### "RuntimeError: tensor size 185 must match 1160"
Attention mask mismatch in embedding extraction. Ensure you are using the latest `extract_embeddings.py` which builds the attention mask over `prefix_len + query_len`, not just `query_len`.

### "CondaError: Run conda init before conda activate" in shell scripts
Your conda environment is already active (you can see `(llmvs)` in your prompt). Run the python commands directly instead of using the shell scripts.

### "Training fold X has best tau at epoch 10 then drops"
This is a learning rate sensitivity issue. The effective LR is 10x lower than the config value in the current implementation. If you see a spike at epoch 10-20, the LR is still too high. Try:
```python
# In train.py, change the optimizer line to:
lr = cfg["lr"] * 0.05   # try 0.05 instead of 0.1
```

---

## Datasets

### SumMe (Gygli et al., ECCV 2014)
- 25 user-generated videos, 1–6 min, avg 2:40
- Topics: holidays, events, sports
- Annotations: 15–18 raters, binary frame-level selection
- GT: averaged binary → continuous [0,1] with shot smoothing

### TVSum (Song et al., CVPR 2015)
- 50 YouTube videos, 2–10 min, avg 4:11
- 10 categories: VT, DO, GA, PR, PD, CK, NE, HT, DS, VU
- Annotations: 20 raters, continuous 1–5 importance per shot
- GT: original TSV from Zenodo (`ydata-tvsum50-anno.tsv`)

> **Important:** The standard h5 distribution of TVSum contains only binary `user_summary`
> (copied from SumMe's format). The correct TVSum annotations are continuous per-user scores
> from the original Zenodo release. This project uses the correct annotations.

### Evaluation Protocol
- 5-fold cross-validation for both datasets
- Metrics: **Kendall's τ** and **Spearman's ρ** (rank-order correlation)
- F1 score excluded — biases toward short shots over semantically important shots

---

## Paper Reference

```bibtex
@inproceedings{lee2025llmvs,
  title     = {Video Summarization with Large Language Models},
  author    = {Lee, Min Jung and Gong, Dayoung and Cho, Minsu},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision
               and Pattern Recognition (CVPR)},
  pages     = {18981--18991},
  year      = {2025}
}
```

---

## Acknowledgements

This work was carried out under the supervision of **Dr. Dinesh Singh**, Associate Professor, School of Computing and Electrical Engineering (SCEE), Indian Institute of Technology Mandi, as part of the Summer Research Internship 2025.

The original LLMVS method is the work of Min Jung Lee, Dayoung Gong, and Minsu Cho at POSTECH, supported by NRF, IITP, and KISED grants from the Korean government.
