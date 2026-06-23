"""
Dataset loader — properly aligns ALL scores to subsampled pick indices.
"""

import os
import json
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class VideoSummarizationDataset(Dataset):
    def __init__(
        self,
        video_keys  : list,
        embed_dir   : str,
        h5_path     : str,
        dataset_type: str = "summe",
        caption_dir : str = None,
    ):
        self.video_keys   = video_keys
        self.embed_dir    = embed_dir
        self.h5_path      = h5_path
        self.dataset_type = dataset_type
        self.caption_dir  = caption_dir

        self._gt   = {}
        self._ua   = {}

        with h5py.File(h5_path, "r") as hf:
            first = list(hf.keys())[0]
            print(f"  H5 keys: {list(hf[first].keys())}")

            for vk in video_keys:
                grp  = hf[vk]
                keys = list(grp.keys())

                # ── Get T from embedding file ──────────────────────────────
                npy = os.path.join(embed_dir, f"{vk}.npy")
                T   = np.load(npy, mmap_mode='r').shape[0] \
                      if os.path.exists(npy) else None

                # ── Get raw pick indices from captions ─────────────────────
                picks = None
                if caption_dir:
                    cp = os.path.join(caption_dir, f"{vk}.json")
                    if os.path.exists(cp):
                        with open(cp) as f:
                            picks = np.array(json.load(f)["picks"], dtype=int)

                # ── Build mapping: pick index → raw frame index ────────────
                total_frames = int(grp["length"][()]) \
                               if "length" in keys else None

                def picks_to_raw_idx(arr_len):
                    """Map picks to indices into an array of arr_len."""
                    if picks is not None and T is not None:
                        tf = total_frames if total_frames else arr_len
                        idx = np.round(
                            picks.astype(float) * arr_len / tf
                        ).astype(int).clip(0, arr_len - 1)
                        return idx
                    elif T is not None:
                        return np.linspace(0, arr_len-1, T).astype(int)
                    return np.arange(arr_len)

                # ── Training GT score ──────────────────────────────────────
                if "gtscore" in keys:
                    gt_full = grp["gtscore"][()].astype(np.float32)
                    idx     = picks_to_raw_idx(len(gt_full))
                    raw     = gt_full[idx]
                elif "user_summary" in keys:
                    gt_all = grp["gtscore"][:].astype(np.float32)
                    # Shot-level smoothing
                    if "change_points" in keys:
                        smoothed = np.zeros_like(gt_full)
                        for s, e in grp["change_points"][()]:
                            s, e = int(s), min(int(e)+1, len(gt_full))
                            smoothed[s:e] = gt_full[s:e].mean()
                        gt_full = smoothed
                    idx = picks_to_raw_idx(len(gt_full))
                    raw = gt_full[idx]
                else:
                    raise RuntimeError(f"No score for {vk}")

                if T is not None and len(raw) != T:
                    raw = raw[:T]

                mn, mx = raw.min(), raw.max()
                self._gt[vk] = (raw - mn) / (mx - mn) \
                               if mx > mn else np.full(len(raw), 0.5, dtype=np.float32)

                # ── Per-user scores for evaluation ─────────────────────────
                ua_key = "user_anno" if "user_anno" in keys \
                         else ("user_summary" if "user_summary" in keys else None)
                if ua_key:
                    ua = grp[ua_key][()].astype(np.float32)
                    if ua.ndim == 1:
                        ua = ua[np.newaxis, :]
                    # Align each user's scores to picks
                    idx_ua = picks_to_raw_idx(ua.shape[1])
                    ua     = ua[:, idx_ua]
                    if T is not None and ua.shape[1] != T:
                        ua = ua[:, :T]
                    mn_u  = ua.min(1, keepdims=True)
                    mx_u  = ua.max(1, keepdims=True)
                    denom = np.where(mx_u > mn_u, mx_u - mn_u, 1.0)
                    self._ua[vk] = (ua - mn_u) / denom

    def __len__(self):
        return len(self.video_keys)

    def __getitem__(self, idx):
        vk  = self.video_keys[idx]
        npy = os.path.join(self.embed_dir, f"{vk}.npy")
        if not os.path.exists(npy):
            raise FileNotFoundError(f"Missing: {npy}")
        emb = torch.from_numpy(np.load(npy)).float()
        gt  = torch.from_numpy(self._gt[vk]).float()
        T   = min(emb.shape[0], gt.shape[0])
        return emb[:T], gt[:T], vk, self._ua.get(vk, None)