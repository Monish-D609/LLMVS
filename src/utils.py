import os
import random
import yaml
import numpy as np
import torch


def load_config(path: str) -> dict:
    with open(path) as fp:
        cfg = yaml.safe_load(fp)
    return cfg


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    mn, mx = scores.min(), scores.max()
    if mx > mn:
        return (scores - mn) / (mx - mn)
    return np.zeros_like(scores)
