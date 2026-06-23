"""
data/prepare_data.py
Downloads ALL required data:
  1. SumMe + TVSum h5 files (annotations, GT scores, KTS segments)
  2. SumMe raw videos (from ETH Zurich)
  3. TVSum raw videos (from GitHub release)
  4. Generates 5-fold split JSON files

Run:
    python data/prepare_data.py
"""

import os
import sys
import json
import subprocess
import zipfile
import tarfile
import urllib.request
import shutil
import numpy as np
import h5py
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
DATASET_DIR = ROOT / "datasets"

SUMME_H5    = DATASET_DIR / "eccv16_dataset_summe_google_pool5.h5"
TVSUM_H5    = DATASET_DIR / "eccv16_dataset_tvsum_google_pool5.h5"
SUMME_VID   = DATASET_DIR / "summe_videos"
TVSUM_VID   = DATASET_DIR / "tvsum_videos"

# ──────────────────────────────────────────────────────────────────────────────
# Download sources
# ──────────────────────────────────────────────────────────────────────────────

# H5 files — from KaiyangZhou/pytorch-vsumm-reinforce (Google Drive)
H5_FILES = {
    "summe": {
        "gdrive_id": "1GnGlFRV2W1GT7n_SOXIF0_0B7y8j5gYW",
        "dest"     : SUMME_H5,
        "size_mb"  : 430,
    },
    "tvsum": {
        "gdrive_id": "1LtzCjzT0ZTK-3yNVYOxYLURaWGJIkgpG",
        "dest"     : TVSUM_H5,
        "size_mb"  : 756,
    },
}

# Raw videos — official sources
SUMME_ZIP_URL = (
    "https://people.ee.ethz.ch/~gyglim/vsum/SumMe.zip"
)
# TVSum videos are distributed via GitHub releases
TVSUM_VIDEO_GDRIVE_ID = "0B-reJkR9pDxsUFdtV1ZFZXdacUk"  # ~4 GB zip


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def ensure_gdown():
    try:
        import gdown
        return gdown
    except ImportError:
        print("Installing gdown ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown", "-q"])
        import gdown
        return gdown


def download_gdrive(file_id: str, dest: Path, size_mb: int = 0):
    """Download a file from Google Drive using gdown."""
    gdown = ensure_gdown()
    url   = f"https://drive.google.com/uc?id={file_id}"
    print(f"  Downloading from Google Drive → {dest.name}  (~{size_mb} MB) ...")
    gdown.download(url, str(dest), quiet=False)
    if not dest.exists():
        raise RuntimeError(f"Download failed: {dest}")
    print(f"  ✓ Saved: {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")


def download_url(url: str, dest: Path):
    """Download a file from a direct URL with a progress bar."""
    print(f"  Downloading {url} ...")

    def reporthook(count, block_size, total_size):
        if total_size > 0:
            pct = min(100, int(count * block_size * 100 / total_size))
            mb  = count * block_size / 1e6
            print(f"\r  {pct}%  {mb:.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, str(dest), reporthook)
    print()
    print(f"  ✓ Saved: {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")


def extract_zip(zip_path: Path, dest_dir: Path):
    print(f"  Extracting {zip_path.name} → {dest_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    print(f"  ✓ Extracted.")


def extract_tar(tar_path: Path, dest_dir: Path):
    print(f"  Extracting {tar_path.name} → {dest_dir} ...")
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(dest_dir)
    print(f"  ✓ Extracted.")


# ──────────────────────────────────────────────────────────────────────────────
# Step 1 — H5 files
# ──────────────────────────────────────────────────────────────────────────────

def download_h5_files():
    print("\n" + "="*60)
    print("STEP 1: Downloading H5 annotation files")
    print("="*60)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    for name, info in H5_FILES.items():
        dest = info["dest"]
        if dest.exists():
            print(f"  [{name}] Already exists: {dest.name}  — skipping.")
            continue
        download_gdrive(info["gdrive_id"], dest, info["size_mb"])

    # Verify both files open correctly
    for name, info in H5_FILES.items():
        try:
            with h5py.File(info["dest"], "r") as hf:
                n = len(hf.keys())
            print(f"  [{name}] Verified: {n} videos inside.")
        except Exception as e:
            print(f"  [{name}] WARNING: Could not open h5 file: {e}")


# ──────────────────────────────────────────────────────────────────────────────
# Step 2 — SumMe raw videos
# ──────────────────────────────────────────────────────────────────────────────

def download_summe_videos():
    print("\n" + "="*60)
    print("STEP 2: Downloading SumMe raw videos (~1.5 GB)")
    print("="*60)

    SUMME_VID.mkdir(parents=True, exist_ok=True)

    # Check if already extracted
    existing = list(SUMME_VID.glob("**/*.mp4")) + list(SUMME_VID.glob("**/*.avi"))
    if len(existing) >= 20:
        print(f"  SumMe videos already present ({len(existing)} files) — skipping.")
        return

    zip_path = DATASET_DIR / "SumMe.zip"
    if not zip_path.exists():
        try:
            download_url(SUMME_ZIP_URL, zip_path)
        except Exception as e:
            print(f"\n  ⚠ Auto-download failed: {e}")
            print("\n  MANUAL DOWNLOAD INSTRUCTIONS for SumMe:")
            print("  1. Go to: https://people.ee.ethz.ch/~gyglim/vsum/")
            print("  2. Click 'SumMe.zip' to download.")
            print(f"  3. Place the zip at: {zip_path}")
            print("  4. Re-run this script.")
            return

    # Extract — SumMe zip contains a folder called "SumMe/videos/"
    extract_zip(zip_path, DATASET_DIR)

    # Flatten: move all video files into SUMME_VID/
    for video in (DATASET_DIR / "SumMe" / "videos").glob("*"):
        if video.suffix.lower() in (".mp4", ".avi", ".mov", ".webm"):
            shutil.move(str(video), str(SUMME_VID / video.name))

    # Clean up zip and intermediate folder
    zip_path.unlink(missing_ok=True)
    summe_extracted = DATASET_DIR / "SumMe"
    if summe_extracted.exists():
        shutil.rmtree(summe_extracted)

    count = len(list(SUMME_VID.glob("*.mp4"))) + len(list(SUMME_VID.glob("*.avi")))
    print(f"  ✓ SumMe: {count} videos saved to {SUMME_VID}")


# ──────────────────────────────────────────────────────────────────────────────
# Step 3 — TVSum raw videos
# ──────────────────────────────────────────────────────────────────────────────

def download_tvsum_videos():
    print("\n" + "="*60)
    print("STEP 3: Downloading TVSum raw videos (~4 GB)")
    print("="*60)

    TVSUM_VID.mkdir(parents=True, exist_ok=True)

    existing = list(TVSUM_VID.glob("**/*.mp4")) + list(TVSUM_VID.glob("**/*.avi"))
    if len(existing) >= 40:
        print(f"  TVSum videos already present ({len(existing)} files) — skipping.")
        return

    zip_path = DATASET_DIR / "tvsum_videos.zip"
    if not zip_path.exists():
        try:
            gdown = ensure_gdown()
            url   = f"https://drive.google.com/uc?id={TVSUM_VIDEO_GDRIVE_ID}"
            print(f"  Downloading TVSum videos from Google Drive (~4 GB) ...")
            gdown.download(url, str(zip_path), quiet=False)
        except Exception as e:
            print(f"\n  ⚠ Auto-download failed: {e}")
            print("\n  MANUAL DOWNLOAD INSTRUCTIONS for TVSum:")
            print("  Option A (YouTube IDs — use yt-dlp):")
            print("    pip install yt-dlp")
            print("    python data/download_tvsum_youtube.py   ← see script below")
            print()
            print("  Option B (Direct zip):")
            print("  1. Go to: https://github.com/yalesong/tvsum")
            print("  2. Follow the dataset download link.")
            print(f"  3. Place the zip at: {zip_path}")
            print("  4. Re-run this script.")
            return

    extract_zip(zip_path, TVSUM_VID)
    zip_path.unlink(missing_ok=True)

    # Flatten structure
    for video in TVSUM_VID.rglob("*"):
        if video.suffix.lower() in (".mp4", ".avi", ".mov", ".webm", ".mkv"):
            dest = TVSUM_VID / video.name
            if video != dest:
                shutil.move(str(video), str(dest))

    count = len(list(TVSUM_VID.glob("*.mp4")))
    print(f"  ✓ TVSum: {count} videos saved to {TVSUM_VID}")


# ──────────────────────────────────────────────────────────────────────────────
# Step 4 — 5-fold splits
# ──────────────────────────────────────────────────────────────────────────────

def build_fold_splits():
    print("\n" + "="*60)
    print("STEP 4: Building 5-fold cross-validation splits")
    print("="*60)

    for dset, h5_path in [("summe", SUMME_H5), ("tvsum", TVSUM_H5)]:
        out_path = DATASET_DIR / f"{dset}_splits.json"
        if out_path.exists():
            print(f"  [{dset}] Splits already exist — skipping.")
            continue

        if not h5_path.exists():
            print(f"  [{dset}] H5 not found, skipping splits.")
            continue

        with h5py.File(h5_path, "r") as hf:
            video_keys = sorted(hf.keys())

        n_videos = len(video_keys)
        indices  = np.arange(n_videos)
        rng      = np.random.default_rng(42)
        rng.shuffle(indices)

        n_folds   = 5
        fold_size = n_videos // n_folds
        splits    = []
        for k in range(n_folds):
            test_idx  = indices[k * fold_size : (k + 1) * fold_size].tolist()
            train_idx = [i for i in indices.tolist() if i not in test_idx]
            splits.append({
                "train": [video_keys[i] for i in train_idx],
                "test" : [video_keys[i] for i in test_idx],
            })

        with open(out_path, "w") as fp:
            json.dump(splits, fp, indent=2)
        print(f"  [{dset}] {n_videos} videos → 5 folds saved: {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Step 5 — Verify and print summary
# ──────────────────────────────────────────────────────────────────────────────

def print_summary():
    print("\n" + "="*60)
    print("DOWNLOAD SUMMARY")
    print("="*60)

    checks = {
        "SumMe H5"       : SUMME_H5,
        "TVSum H5"       : TVSUM_H5,
        "SumMe splits"   : DATASET_DIR / "summe_splits.json",
        "TVSum splits"   : DATASET_DIR / "tvsum_splits.json",
    }
    for label, path in checks.items():
        status = "✓" if path.exists() else "✗ MISSING"
        mb     = f"{path.stat().st_size/1e6:.0f} MB" if path.exists() else ""
        print(f"  {status}  {label:<20} {path.name}  {mb}")

    summe_vids = len(list(SUMME_VID.glob("*.mp4"))) + \
                 len(list(SUMME_VID.glob("*.avi"))) if SUMME_VID.exists() else 0
    tvsum_vids = len(list(TVSUM_VID.glob("*.mp4"))) + \
                 len(list(TVSUM_VID.glob("*.avi"))) if TVSUM_VID.exists() else 0

    sv = "✓" if summe_vids >= 20 else f"✗ only {summe_vids}/25"
    tv = "✓" if tvsum_vids >= 40 else f"✗ only {tvsum_vids}/50"
    print(f"  {sv}  SumMe videos        {summe_vids}/25 mp4 files")
    print(f"  {tv}  TVSum videos        {tvsum_vids}/50 mp4 files")

    print()
    if summe_vids < 20 or tvsum_vids < 40:
        print("  ⚠  Some videos missing. Caption generation needs raw videos.")
        print("     See MANUAL DOWNLOAD INSTRUCTIONS printed above, or use")
        print("     the yt-dlp fallback:  python data/download_tvsum_youtube.py")
    else:
        print("  All files present. Ready to run:")
        print("    python precompute/generate_captions.py --config configs/summe.yaml")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    download_h5_files()
    download_summe_videos()
    download_tvsum_videos()
    build_fold_splits()
    print_summary()
