"""
Phase 2: Extract Llama-2 embeddings (frozen).
Runs prefix+query+answer as one sequence — avoids all KV cache format issues.

Usage: python precompute/extract_embeddings.py --config configs/summe.yaml --fold 0
"""

import os
import sys
import json
import argparse
import h5py
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.prompts import (
    build_prefix_text, build_query_text,
    build_query, B_INST, E_INST, B_SYS, E_SYS, SYSTEM_INSTRUCTION,
)
from src.utils import load_config


# ── Model loading ──────────────────────────────────────────────────────────────

def load_llama(model_name, load_in_4bit):
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    print(f"  Loading Llama-2: {model_name}  4bit={load_in_4bit}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token

    kwargs = dict(device_map="auto", torch_dtype=torch.float16)
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit              = True,
            bnb_4bit_compute_dtype    = torch.float16,
            bnb_4bit_use_double_quant = True,
            bnb_4bit_quant_type       = "nf4",
        )
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return tokenizer, model


# ── H5 score key detection ─────────────────────────────────────────────────────

def detect_score_key(h5_path):
    CANDIDATES = [
        "gtscore", "gt_score", "user_summary", "user_anno",
        "anno_scores", "scores", "importance_scores", "label",
    ]
    with h5py.File(h5_path, "r") as hf:
        first_vid = list(hf.keys())[0]
        available = list(hf[first_vid].keys())
        print(f"  H5 keys for '{first_vid}': {available}")
        for c in CANDIDATES:
            if c in available:
                print(f"  Using score key: '{c}'")
                return c
        for k in available:
            try:
                arr = hf[first_vid][k][:]
                if arr.ndim in [1, 2]:
                    print(f"  Using score key (fallback): '{k}'")
                    return k
            except Exception:
                continue
    raise RuntimeError(f"Cannot find score key. Available: {available}")


# ── ICL example sampling ───────────────────────────────────────────────────────

def sample_icl_examples(train_keys, caption_dir, h5_path,
                         window_sizes=(13, 7, 11),
                         target_scores=(1, 5, 9), seed=42):
    rng       = np.random.default_rng(seed)
    score_key = detect_score_key(h5_path)
    examples  = []

    with h5py.File(h5_path, "r") as hf:
        for ws, tgt in zip(window_sizes, target_scores):
            found = False
            for vk in rng.permutation(train_keys):
                cp = os.path.join(caption_dir, f"{vk}.json")
                if not os.path.exists(cp):
                    continue
                with open(cp) as fp:
                    cd = json.load(fp)
                picks = cd["picks"]
                caps  = cd["captions"]

                raw = hf[vk][score_key][:]
                if raw.ndim == 2:
                    raw = raw.mean(axis=0)
                raw = raw.astype(np.float32)

                mn, mx = raw.min(), raw.max()
                gn = (raw - mn) / (mx - mn + 1e-8)
                gi = np.round(gn * 9 + 1).astype(int).clip(1, 10)

                cands = np.where(np.abs(gi - tgt) <= 1)[0]
                if not len(cands):
                    continue

                t     = int(rng.choice(cands))
                T     = len(picks)
                half  = ws // 2
                start = max(0, min(t - half, T - ws))
                end   = min(start + ws, T)
                wc    = [caps.get(str(int(picks[i])), "A frame.")
                         for i in range(start, end)]
                examples.append({
                    "captions": wc,
                    "center"  : t - start + 1,
                    "score"   : int(gi[t]),
                })
                found = True
                break

            if not found:
                examples.append({
                    "captions": ["A frame from the video."] * ws,
                    "center"  : ws // 2 + 1,
                    "score"   : tgt,
                })

    return examples


# ── Core: build full prompt string ─────────────────────────────────────────────

def build_full_prompt_str(examples, query_captions, query_center):
    """
    Assemble the complete Llama-2 chat prompt as one string:
      <s>[INST] <<SYS>>...system...<</SYS>>
      example1_user [/INST] score: N </s><s>[INST]
      example2_user [/INST] score: N </s><s>[INST]
      example3_user [/INST] score: N </s><s>[INST]
      query_user [/INST]
    """
    ex_turns = ""
    for ex in examples:
        user_part = build_query(ex["captions"], ex["center"])
        ans_part  = f"score: {ex['score']}"
        ex_turns += f"{user_part} {E_INST} {ans_part} </s><s>{B_INST} "

    query_str = build_query(query_captions, query_center)

    prompt = (
        f"<s>{B_INST} {B_SYS}{SYSTEM_INSTRUCTION}{E_SYS}"
        f"{ex_turns}"
        f"{query_str} {E_INST}"
    )
    return prompt, query_str


# ── Per-frame embedding extraction ────────────────────────────────────────────

@torch.inference_mode()
def extract_frame_embedding(
    examples,
    query_captions,
    query_center,
    tokenizer,
    model,
    max_new_tokens = 10,
    llm_hidden_dim = 5120,
):
    """
    Full single-sequence approach — no KV cache splitting.

    Steps:
      1. Build full prompt (prefix + query).
      2. Generate answer tokens ("score: N") with model.generate().
      3. Run model.model() on full sequence (prompt + answer) in one pass.
      4. Identify query token positions and answer token positions.
      5. Concat q+a embeddings → max-pool → [D].
    """
    device = next(model.parameters()).device

    # ── 1. Build prompt ──
    prompt_str, query_str = build_full_prompt_str(examples, query_captions, query_center)

    # ── 2. Tokenise full prompt ──
    prompt_ids = tokenizer(
        prompt_str,
        return_tensors     = "pt",
        add_special_tokens = False,   # <s> is already in prompt_str
    ).input_ids.to(device)

    # ── 3. Tokenise query alone (to find its length) ──
    query_ids_only = tokenizer(
        query_str,
        return_tensors     = "pt",
        add_special_tokens = False,
    ).input_ids
    Lq = query_ids_only.shape[1]

    # ── 4. Generate answer ──
    attn_mask = torch.ones_like(prompt_ids)
    gen_out   = model.generate(
        input_ids      = prompt_ids,
        attention_mask = attn_mask,
        max_new_tokens = max_new_tokens,
        do_sample      = False,
        pad_token_id   = tokenizer.eos_token_id,
    )
    # gen_out: [1, len(prompt) + La]
    La         = gen_out.shape[1] - prompt_ids.shape[1]
    full_ids   = gen_out                            # [1, Lprompt + La]

    # ── 5. Forward pass through model.model() — single sequence, no KV split ──
    full_attn  = torch.ones_like(full_ids)
    embed_out  = model.model(
        input_ids      = full_ids,
        attention_mask = full_attn,
        use_cache      = False,
        return_dict    = True,
    )
    # last_hidden_state: [1, Lprompt+La, D]  — AFTER final RMS-Norm
    all_emb    = embed_out.last_hidden_state[0]     # [Lprompt+La, D]

    # ── 6. Slice out query and answer token embeddings ──
    Lprompt    = prompt_ids.shape[1]
    # Query tokens are the last Lq tokens of the prompt
    q_start    = Lprompt - Lq
    q_end      = Lprompt
    q_emb      = all_emb[q_start:q_end]             # [Lq, D]

    if La > 0:
        a_emb  = all_emb[Lprompt:]                  # [La, D]
    else:
        a_emb  = torch.zeros(1, llm_hidden_dim,
                             device=device, dtype=all_emb.dtype)

    # ── 7. Concat q+a → max-pool → [D] ──
    qa_emb  = torch.cat([q_emb, a_emb], dim=0)      # [Lq+La, D]
    pooled  = qa_emb.max(dim=0).values               # [D]
    return pooled.float().cpu().numpy()


# ── Per-video processing ───────────────────────────────────────────────────────

def process_video(vkey, cfg, tokenizer, model, examples, out_dir):
    out_path = os.path.join(out_dir, f"{vkey}.npy")
    if os.path.exists(out_path):
        tqdm.write(f"  [{vkey}] already done — skipping.")
        return

    cap_path = os.path.join(cfg["caption_dir"], f"{vkey}.json")
    if not os.path.exists(cap_path):
        tqdm.write(f"  WARNING: captions missing for {vkey} — skipping.")
        return

    with open(cap_path) as fp:
        cap_data = json.load(fp)

    picks = cap_data["picks"]
    caps  = cap_data["captions"]
    T     = len(picks)
    w     = cfg["window_size"]
    D     = cfg["llm_hidden_dim"]

    video_embeddings = np.zeros((T, D), dtype=np.float32)

    for t in tqdm(range(T), desc=vkey, leave=False, ncols=80):
        half   = w // 2
        start  = max(0, min(t - half, T - w))
        end    = min(start + w, T)
        wcaps  = [caps.get(str(int(picks[i])), "A frame.")
                  for i in range(start, end)]
        center = t - start + 1

        emb = extract_frame_embedding(
            examples       = examples,
            query_captions = wcaps,
            query_center   = center,
            tokenizer      = tokenizer,
            model          = model,
            max_new_tokens = 10,
            llm_hidden_dim = D,
        )
        video_embeddings[t] = emb

    np.save(out_path, video_embeddings)
    tqdm.write(f"  [{vkey}] saved {T} embeddings.")


# ── Main ───────────────────────────────────────────────────────────────────────

def main(cfg, fold):
    with open(cfg["splits_path"]) as fp:
        all_splits = json.load(fp)

    split      = all_splits[fold]
    train_keys = split["train"]
    all_keys   = train_keys + split["test"]

    out_dir = os.path.join(cfg["embed_dir"], f"fold_{fold}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"  Sampling ICL examples from {len(train_keys)} training videos ...")
    examples = sample_icl_examples(
        train_keys, cfg["caption_dir"], cfg["h5_path"]
    )
    print(f"  ICL scores: {[e['score'] for e in examples]}")

    tokenizer, model = load_llama(cfg["llama_model"], cfg["load_in_4bit"])

    for vk in tqdm(all_keys, desc="Videos", ncols=80):
        process_video(vk, cfg, tokenizer, model, examples, out_dir)

    print(f"\nFold {fold} complete → {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/summe.yaml")
    parser.add_argument("--fold",   type=int, default=0)
    args = parser.parse_args()
    main(load_config(args.config), args.fold)