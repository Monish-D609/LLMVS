"""
5-fold cross-validation evaluation.
Usage: python src/evaluate.py --config configs/summe.yaml
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.model   import GlobalContextAggregator
from src.dataset import VideoSummarizationDataset
from src.utils   import load_config


def collate_fn(batch):
    emb, gt, vkey, ua = batch[0]
    return emb, gt, vkey, ua


@torch.inference_mode()
def eval_fold(cfg, fold, device):
    with open(cfg["splits_path"]) as fp:
        splits = json.load(fp)

    embed_dir = os.path.join(cfg["embed_dir"], f"fold_{fold}")
    test_ds = VideoSummarizationDataset(
        splits[fold]["test"], embed_dir, cfg["h5_path"], cfg["dataset"],
        caption_dir=cfg["caption_dir"]
    )

    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=collate_fn)

    model = GlobalContextAggregator(
        llm_hidden_dim = cfg["llm_hidden_dim"],
        hidden_dim     = cfg["hidden_dim"],
        num_heads      = cfg["num_sa_heads"],
        num_layers     = cfg["num_sa_layers"],
        dropout        = cfg["dropout"],
    ).to(device)

    ckpt = os.path.join(cfg["output_dir"], f"fold_{fold}", "best_model.pth")
    if not os.path.exists(ckpt):
        print(f"  No checkpoint at {ckpt}")
        return None, None

    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    taus, rhos = [], []
    for emb, gt, vkey, ua in test_dl:
        pred = model(emb.to(device)).cpu().numpy()

        os.makedirs("outputs/debug_scores", exist_ok=True)

        video_name = (
            vkey[0]
            if isinstance(vkey, (list, tuple))
            else str(vkey)
        )

        

        with open(
            f"outputs/debug_scores/{video_name}_fold_{fold}.json",
            "w"
        ) as f:
            json.dump(pred.tolist(), f, indent=2)
        


        if cfg["dataset"] == "tvsum" and ua is not None:
            for user_score in ua:
                tau, _ = kendalltau(pred, user_score)
                rho, _ = spearmanr(pred, user_score)
                taus.append(0.0 if np.isnan(tau) else tau)
                rhos.append(0.0 if np.isnan(rho) else rho)
        else:
            tau, _ = kendalltau(pred, gt.numpy())
            rho, _ = spearmanr(pred, gt.numpy())
            taus.append(0.0 if np.isnan(tau) else tau)
            rhos.append(0.0 if np.isnan(rho) else rho)

    return float(np.mean(taus)), float(np.mean(rhos))


def main(cfg):
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_tau, all_rho = [], []

    for fold in range(cfg["n_folds"]):
        tau, rho = eval_fold(cfg, fold, device)
        if tau is None:
            continue
        print(f"  Fold {fold}: tau={tau:.4f}  rho={rho:.4f}")
        all_tau.append(tau)
        all_rho.append(rho)

    mt, mr = np.mean(all_tau), np.mean(all_rho)
    print(f"\n{'='*50}")
    print(f"  Dataset : {cfg['dataset'].upper()}")
    print(f"  Avg tau : {mt:.4f}   (paper: SumMe 0.253 / TVSum 0.211)")
    print(f"  Avg rho : {mr:.4f}   (paper: SumMe 0.282 / TVSum 0.275)")
    print(f"{'='*50}")

    os.makedirs(cfg["output_dir"], exist_ok=True)
    with open(os.path.join(cfg["output_dir"], "final_results.json"), "w") as fp:
        json.dump(dict(dataset=cfg["dataset"], tau=mt, rho=mr,
                       per_fold=[dict(fold=i, tau=t, rho=r)
                                 for i,(t,r) in enumerate(zip(all_tau,all_rho))]),
                  fp, indent=2)
    print(f"Saved → {cfg['output_dir']}/final_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/summe.yaml")
    args = parser.parse_args()
    main(load_config(args.config))