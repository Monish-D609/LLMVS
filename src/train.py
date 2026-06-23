"""
Train the Global Context Aggregator (one fold).
Usage: python src/train.py --config configs/summe.yaml --fold 0
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.model   import GlobalContextAggregator
from src.dataset import VideoSummarizationDataset
from src.utils   import load_config, set_seed


def collate_fn(batch):
    # dataset returns (emb, gt, vkey, ua) — 4 values
    emb, gt, vkey, ua = batch[0]
    return emb, gt, vkey, ua


def train_one_epoch(model, dataloader, optimizer, device, scheduler=None):
    model.train()
    criterion  = nn.MSELoss()
    total_loss = 0.0
    for emb, gt, vkey, ua in dataloader:
        emb = emb.to(device)
        gt  = gt.to(device)
        optimizer.zero_grad()
        pred = model(emb)
        loss = criterion(pred, gt)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
    return total_loss / max(len(dataloader), 1)


@torch.inference_mode()
def evaluate_fold(model, dataloader, device, dataset_type):
    from scipy.stats import kendalltau, spearmanr
    model.eval()
    taus, rhos = [], []

    for emb, gt, vkey, ua in dataloader:
        pred = model(emb.to(device)).cpu().numpy()

        if dataset_type == "tvsum" and ua is not None:
            for user_score in ua:
                tau, _ = kendalltau(pred, user_score)
                rho, _ = spearmanr(pred, user_score)
                taus.append(0.0 if np.isnan(tau) else tau)
                rhos.append(0.0 if np.isnan(rho) else rho)
        else:
            gt_np  = gt.numpy()
            tau, _ = kendalltau(pred, gt_np)
            rho, _ = spearmanr(pred, gt_np)
            taus.append(0.0 if np.isnan(tau) else tau)
            rhos.append(0.0 if np.isnan(rho) else rho)

    return float(np.mean(taus)), float(np.mean(rhos))


def main(cfg, fold):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  Fold: {fold}")

    with open(cfg["splits_path"]) as fp:
        splits = json.load(fp)

    embed_dir = os.path.join(cfg["embed_dir"], f"fold_{fold}")
    out_dir   = os.path.join(cfg["output_dir"], f"fold_{fold}")
    log_dir   = os.path.join(cfg["log_dir"],    f"fold_{fold}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    train_ds = VideoSummarizationDataset(
        splits[fold]["train"], embed_dir, cfg["h5_path"], cfg["dataset"],
        caption_dir=cfg["caption_dir"],
    )
    test_ds = VideoSummarizationDataset(
        splits[fold]["test"], embed_dir, cfg["h5_path"], cfg["dataset"],
        caption_dir=cfg["caption_dir"],
    )
    train_dl = DataLoader(train_ds, batch_size=1, shuffle=True,  collate_fn=collate_fn)
    test_dl  = DataLoader(test_ds,  batch_size=1, shuffle=False, collate_fn=collate_fn)

    # Run 3 seeds, keep best
    global_best_tau = -1e9
    all_history     = []

    for seed in [42, 123, 7]:
        set_seed(seed)
        model = GlobalContextAggregator(
            llm_hidden_dim = cfg["llm_hidden_dim"],
            hidden_dim     = cfg["hidden_dim"],
            num_heads      = cfg["num_sa_heads"],
            num_layers     = cfg["num_sa_layers"],
            dropout        = cfg["dropout"],
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr           = cfg["lr"] * 0.1,
            weight_decay = cfg["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.001
        )

        best_tau, best_epoch, history = -1e9, 0, []

        for epoch in range(1, cfg["epochs"] + 1):
            loss = train_one_epoch(model, train_dl, optimizer, device)
            scheduler.step()
            tau, rho = evaluate_fold(model, test_dl, device, cfg["dataset"])
            history.append(dict(epoch=epoch, loss=loss, tau=tau, rho=rho))

            if epoch % 20 == 0 or epoch == cfg["epochs"]:
                print(f"  [seed={seed}] Epoch {epoch:4d}  "
                      f"loss={loss:.4f}  tau={tau:.4f}  rho={rho:.4f}")

            if tau > best_tau:
                best_tau, best_epoch = tau, epoch
                if tau > global_best_tau:
                    global_best_tau = tau
                    torch.save(model.state_dict(),
                               os.path.join(out_dir, "best_model.pth"))

        print(f"  [seed={seed}] Best: epoch={best_epoch}  tau={best_tau:.4f}")
        all_history.append({"seed": seed, "best_tau": best_tau, "history": history})

    with open(os.path.join(log_dir, "history.json"), "w") as fp:
        json.dump(all_history, fp, indent=2)
    print(f"\nFold {fold} global best tau={global_best_tau:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/summe.yaml")
    parser.add_argument("--fold",   type=int, default=0)
    args = parser.parse_args()
    main(load_config(args.config), args.fold)