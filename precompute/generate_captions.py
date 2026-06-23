"""
Phase 1: Generate per-frame captions using LLaVA-1.5-7B (frozen).
Robust version with fallback frame extraction and full error logging.

Usage:
    python precompute/generate_captions.py --config configs/tvsum.yaml
"""

import os
import sys
import json
import argparse
import subprocess
import h5py
import numpy as np
import cv2
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.utils import load_config

PROMPT = "Provide a detailed one-sentence description of this image."
TVSUM_VIDEO_IDS = [
    "0tmA_C6XwfM", "37rzWOQsNIw", "3eYKfiOEJNs",
    "4wU_LUjG5Ic", "91IHQYk1IQM", "98MoyGZKHXc",
    "akI8YFjEmUw", "AwmHb44_ouw", "b626MiF1ew4",
    "Bhxk-O1Y7Ho", "byxOvuiIJV0", "cjibtmSLxQ4",
    "E11zDS9XGzg", "EE-bNr36nyA", "eQu1rNs0an0",
    "EYqVtI9YWJA", "GsAD1KT1xo8", "gzDbaEs1Rlg",
    "Hl-__g2gn_A", "i3wAGJaaktw", "J0nA4VgnoCo",
    "JgHubY5Vw3Y", "jcoYJXDG9sw", "JKpqYvAdIsw",
    "NyBmCxDoHJU", "oDXZc0tZe04", "PJrm840pAUI",
    "z_6gVvQb2d0", "qqR6AEXwxoQ", "RBCABdttQmI",
    "sTEELN-vY30", "VuWGsYPqAX8", "WG0MBPpPC6I",
    "WxtbjNsCQ8A", "xwqBXPGE9pQ", "Yi4Ij2NM7U4",
    "_xMr-HKMfVA", "-esJrBWj2d8"
]


# ── Model loading ──────────────────────────────────────────────────────────────

def load_llava(model_name, load_in_4bit):
    import transformers
    from packaging import version
    print(f"  transformers: {transformers.__version__}")
    if version.parse(transformers.__version__) < version.parse("4.36.0"):
        raise RuntimeError("Run: pip install transformers==4.36.2 --force-reinstall")

    from transformers import (
        LlavaForConditionalGeneration, AutoProcessor,
        AutoTokenizer, BitsAndBytesConfig,
    )
    print(f"  Loading LLaVA: {model_name}  4bit={load_in_4bit}")
    kw = dict(device_map="auto", torch_dtype=torch.float16)
    if load_in_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
        )
    model = LlavaForConditionalGeneration.from_pretrained(model_name, **kw)
    model.eval()
    print("  Model loaded.")

    proc = None
    for use_fast in [False, True]:
        try:
            proc = AutoProcessor.from_pretrained(model_name, use_fast=use_fast)
            print(f"  Processor loaded (use_fast={use_fast})")
            break
        except Exception as e:
            print(f"  use_fast={use_fast} failed: {e}")

    if proc is None:
        try:
            from transformers import LlavaProcessor, CLIPImageProcessor
            tok  = AutoTokenizer.from_pretrained(model_name, use_fast=False, legacy=True)
            proc = LlavaProcessor(
                tokenizer=tok,
                image_processor=CLIPImageProcessor.from_pretrained(model_name),
            )
            print("  Processor built manually.")
        except Exception as e:
            raise RuntimeError(
                f"Cannot load processor: {e}\n"
                f"Run: pip install transformers==4.36.2 tokenizers==0.15.2 --force-reinstall"
            )
    return model, proc


# ── Caption generation ─────────────────────────────────────────────────────────

@torch.inference_mode()
def caption_frame(img: Image.Image, model, proc, max_new=77) -> str:
    try:
        prompt = "USER: <image>\n" + PROMPT + "\nASSISTANT:"
        inp = proc(text=prompt, images=img, return_tensors="pt").to(model.device)
        if "pixel_values" in inp:
            inp["pixel_values"] = inp["pixel_values"].to(
                next(model.parameters()).dtype
            )
        out = model.generate(
            **inp,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=proc.tokenizer.eos_token_id,
        )
        cap = proc.tokenizer.decode(
            out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        for pfx in ["ASSISTANT:", "assistant:", "Assistant:"]:
            if cap.startswith(pfx):
                cap = cap[len(pfx):].strip()
        return cap if cap else "A frame from the video."
    except Exception as e:
        print("\nCAPTION FAILED")
        print("ERROR:", repr(e))
        raise  # never let caption crash the loop


# ── Frame extraction — multiple strategies ─────────────────────────────────────

def probe_video(video_path: str) -> dict:
    """Return basic info about a video file."""
    cap = cv2.VideoCapture(video_path)
    info = {
        "opened"    : cap.isOpened(),
        "fps"       : cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width"     : int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height"    : int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def extract_frame_seek(video_path: str, frame_idx: int) -> Image.Image | None:
    """Strategy 1: Direct seek (fastest, works for most mp4s)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return None
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def extract_frame_sequential(video_path: str, frame_idx: int) -> Image.Image | None:
    """Strategy 2: Read sequentially up to frame_idx.
    Slower but works for containers that don't support seeking (webm, some mkv)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return None
    current = 0
    ret, frame = False, None
    while current <= frame_idx:
        ret, frame = cap.read()
        if not ret:
            break
        current += 1
    cap.release()
    if not ret or frame is None:
        return None
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def extract_frame_ffmpeg(video_path: str, frame_idx: int, fps: float = 30.0) -> Image.Image | None:
    """Strategy 3: Use ffmpeg directly — handles almost any codec/container."""
    try:
        timestamp = frame_idx / max(fps, 1.0)
        cmd = [
            "ffmpeg", "-ss", str(timestamp),
            "-i", video_path,
            "-vframes", "1",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-loglevel", "quiet",
            "pipe:1",
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        if result.returncode != 0 or len(result.stdout) == 0:
            return None
        import io
        img = Image.open(io.BytesIO(result.stdout)).convert("RGB")
        return img
    except Exception:
        return None


def extract_frame_robust(video_path: str, frame_idx: int, fps: float = 30.0,
                          verbose: bool = False) -> tuple[Image.Image | None, str]:
    """Try all strategies in order. Returns (image, strategy_used)."""

    # Strategy 1: direct seek
    img = extract_frame_seek(video_path, frame_idx)
    if img is not None:
        return img, "seek"

    if verbose:
        print(f"      seek failed for frame {frame_idx}, trying sequential ...")

    # Strategy 2: sequential read (capped at 500 frames for speed)
    if frame_idx < 500:
        img = extract_frame_sequential(video_path, frame_idx)
        if img is not None:
            return img, "sequential"

    if verbose:
        print(f"      sequential failed, trying ffmpeg ...")

    # Strategy 3: ffmpeg
    img = extract_frame_ffmpeg(video_path, frame_idx, fps)
    if img is not None:
        return img, "ffmpeg"

    return None, "all_failed"


def make_placeholder() -> Image.Image:
    return Image.fromarray(np.full((336, 336, 3), 128, dtype=np.uint8))


# ── Video file search ──────────────────────────────────────────────────────────

def find_video(video_dir: str, name: str) -> str | None:
    if not video_dir or not os.path.isdir(video_dir):
        return None
    for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm", ".MP4"]:
        p = os.path.join(video_dir, name + ext)
        if os.path.exists(p):
            return p
    # Recursive search
    for root, _, files in os.walk(video_dir):
        for f in files:
            stem, sfx = os.path.splitext(f)
            if stem == name and sfx.lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                return os.path.join(root, f)
    return None


def try_remux_video(video_path: str) -> str | None:
    """
    If cv2 can't seek the video, remux it to a seekable mp4 using ffmpeg.
    Returns path to remuxed file, or None if ffmpeg not available.
    """
    try:
        out_path = video_path + "_remuxed.mp4"
        if os.path.exists(out_path):
            return out_path
        cmd = [
            "ffmpeg", "-i", video_path,
            "-c", "copy",           # no re-encoding, just remux
            "-movflags", "+faststart",
            "-loglevel", "quiet",
            "-y", out_path,
        ]
        r = subprocess.run(cmd, capture_output=True, timeout=120)
        if r.returncode == 0 and os.path.exists(out_path):
            return out_path
    except Exception:
        pass
    return None


# ── Main ───────────────────────────────────────────────────────────────────────

def process_video(vkey, picks, vid_name, video_dir, model, proc, out_path):
    """Process one video. Returns number of captions generated."""

    # Locate video file
    video_path = find_video(video_dir, vid_name)

    if video_path is None:
        tqdm.write(f"  [{vkey}] VIDEO NOT FOUND for '{vid_name}' — using placeholders.")
        video_path = None
        fps = 30.0
        use_ffmpeg_fallback = False
    else:
        info = probe_video(video_path)
        fps  = info["fps"] if info["fps"] > 0 else 30.0
        use_ffmpeg_fallback = True

        if not info["opened"]:
            tqdm.write(f"  [{vkey}] cv2 cannot open '{os.path.basename(video_path)}' — trying remux ...")
            remuxed = try_remux_video(video_path)
            if remuxed:
                tqdm.write(f"  [{vkey}] Using remuxed file.")
                video_path = remuxed
                info = probe_video(video_path)
                fps  = info["fps"] if info["fps"] > 0 else 30.0
            else:
                tqdm.write(f"  [{vkey}] Remux failed — will use ffmpeg frame extraction.")

        tqdm.write(
            f"  [{vkey}] {os.path.basename(video_path)} | "
            f"fps={fps:.1f} | frames={info.get('frame_count',0)} | "
            f"{info.get('width',0)}x{info.get('height',0)}"
        )

    captions   = {}
    strategies = {}   # track which strategy worked for each frame
    failed_frames = []

    for global_idx in tqdm(picks, desc=vkey, leave=False, ncols=80):
        frame_idx = int(global_idx)

        if video_path is not None:
            img, strategy = extract_frame_robust(
                video_path, frame_idx, fps, verbose=False
            )
        else:
            img, strategy = None, "no_video"

        if img is None:
            img      = make_placeholder()
            strategy = "placeholder"
            failed_frames.append(frame_idx)

        # caption = caption_frame(img, model, proc)
        try:
            caption = caption_frame(img, model, proc)

        except Exception as e:

            print(
                f"Skipping frame {frame_idx} "
                f"of {vid_name}: {e}"
            )

            torch.cuda.empty_cache()

            continue

        captions[str(frame_idx)] = caption

    # Log extraction summary
    tqdm.write(
        f"  [{vkey}] {len(captions)}/{len(picks)} captions | "
        f"strategies: {strategies}"
    )
    if len(failed_frames) > 5:
        tqdm.write(f"  [{vkey}] WARNING: {len(failed_frames)} frames used placeholder")

    return captions


def main(cfg):
    os.makedirs(cfg["caption_dir"], exist_ok=True)

    # Log file for debugging
    log_path = os.path.join(cfg["caption_dir"], "_generation_log.json")
    log      = {}
    if os.path.exists(log_path):
        with open(log_path) as fp:
            log = json.load(fp)

    model, proc = load_llava(cfg["llava_model"], cfg["load_in_4bit"])

    with h5py.File(cfg["h5_path"], "r") as hf:
        video_keys = sorted(
            hf.keys(),
            key=lambda x: int(x.split("_")[1])
        )

    print(f"\nGenerating captions for {len(video_keys)} videos ...\n")

    for vkey in tqdm(video_keys, desc="Videos", ncols=80):

        out_path = os.path.join(
            cfg["caption_dir"],
            f"{vkey}.json"
        )

        # Skip only if captions are already present
        if os.path.exists(out_path):

            try:
                with open(out_path) as fp:
                    existing = json.load(fp)

                captions = existing.get("captions", {})

                # Already generated -> skip
                if len(captions) > 0:

                    tqdm.write(
                        f"  [{vkey}] {len(captions)} captions exist — skipping."
                    )

                    continue

                # File exists but captions are empty
                tqdm.write(
                    f"  [{vkey}] empty captions — regenerating."
                )

            except Exception:

                tqdm.write(
                    f"  [{vkey}] invalid json — regenerating."
                )

        # TVSum video mapping
        idx = int(vkey.split("_")[1]) - 1

        with open("tvsum_data/data/ydata-tvsum50-info.tsv") as f:
            next(f)
            ids = [line.strip().split("\t")[1] for line in f]

        vid_name = ids[idx]

        video_path = find_video(
            cfg.get("raw_video_dir", ""),
            vid_name
        )

        if video_path is None:

            tqdm.write(
                f"  [{vkey}] Video not found: {vid_name}"
            )

            continue

        info = probe_video(video_path)

        n_frames = info["frame_count"]

        picks = np.arange(0, n_frames, 30)

        captions = process_video(
            vkey=vkey,
            picks=picks,
            vid_name=vid_name,
            video_dir=cfg.get("raw_video_dir", ""),
            model=model,
            proc=proc,
            out_path=out_path,
        )

        print(
            f"DEBUG {vkey}: type={type(captions)} "
            f"len={len(captions)}"
        )

        print(
            f"ABOUT TO SAVE {vkey}: "
            f"{len(captions)} captions"
        )

        # Save
        with open(out_path, "w") as fp:
            json.dump(
                {"video_name": vid_name,
                    "picks"     : picks.tolist(),
                    "captions"  : captions},
                fp, indent=2,
            )

        print(
            f"SAVED {out_path}"
        )

        log[vkey] = {"n_captions": len(captions), "n_picks": len(picks)}
        with open(log_path, "w") as fp:
            json.dump(log, fp, indent=2)

        # Final summary
        print("\n" + "="*55)
        print(f"Caption generation complete → {cfg['caption_dir']}")
        total   = sum(v["n_picks"]    for v in log.values())
        done    = sum(v["n_captions"] for v in log.values())
        print(f"  Total frames : {total}")
        print(f"  Captioned    : {done}")
        incomplete = [k for k,v in log.items() if v["n_captions"] < v["n_picks"]]
        if incomplete:
            print(f"  Incomplete   : {incomplete}")
        print("="*55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tvsum.yaml")
    args = parser.parse_args()
    main(load_config(args.config))