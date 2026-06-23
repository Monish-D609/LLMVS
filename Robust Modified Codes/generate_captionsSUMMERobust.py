"""
Phase 1: Generate per-frame captions using LLaVA-1.5-7B (frozen).

Usage:
    python precompute/generate_captions.py --config configs/summe.yaml
"""

import os
import sys
import json
import argparse
import h5py
import numpy as np
import cv2
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.utils import load_config

# ──────────────────────────────────────────────────────────────────────────────

LLAVA_PROMPT = "Provide a detailed one-sentence description of this image."

SUMME_MAPPING = {
    "video_1": "Air_Force_One",
    "video_2": "Base jumping",
    "video_3": "Bearpark_climbing",
    "video_4": "Bike Polo",
    "video_5": "Bus_in_Rock_Tunnel",
    "video_6": "car_over_camera",
    "video_7": "Car_railcrossing",
    "video_8": "Cockpit_Landing",
    "video_9": "Cooking",
    "video_10": "Eiffel Tower",
    "video_11": "Excavators river crossing",
    "video_12": "Fire Domino",
    "video_13": "Jumps",
    "video_14": "Kids_playing_in_leaves",
    "video_15": "Notre_Dame",
    "video_16": "Paintball",
    "video_17": "paluma_jump",
    "video_18": "playing_ball",
    "video_19": "Playing_on_water_slide",
    "video_20": "Saving dolphines",
    "video_21": "Scuba",
    "video_22": "Statue of Liberty",
    "video_23": "St Maarten Landing",
    "video_24": "Uncut_Evening_Flight",
    "video_25": "Valparaiso_Downhill",
}


def load_llava(model_name: str, load_in_4bit: bool):

    from transformers import (
        LlavaForConditionalGeneration,
        LlavaProcessor,
        AutoTokenizer,
        CLIPImageProcessor,
        BitsAndBytesConfig,
    )

    print(f"  Loading LLaVA: {model_name}  (4-bit={load_in_4bit})")

    kwargs = dict(
        device_map="auto",
        torch_dtype=torch.float16
    )

    if load_in_4bit:

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    model = LlavaForConditionalGeneration.from_pretrained(
        model_name,
        **kwargs
    )

    model.eval()

    try:

        processor = LlavaProcessor.from_pretrained(
            model_name,
            use_fast=False,
            tokenizer_type="llama",
        )

        print("  Processor loaded (slow tokenizer).")

    except Exception as e1:

        print(f"  LlavaProcessor failed ({e1}), building manually ...")

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=False,
            legacy=True,
        )

        image_processor = CLIPImageProcessor.from_pretrained(
            model_name
        )

        processor = LlavaProcessor(
            tokenizer=tokenizer,
            image_processor=image_processor,
        )

        print("  Processor built from components.")

    return model, processor


@torch.inference_mode()
def caption_frame(
    image: Image.Image,
    model,
    processor,
    max_new_tokens: int = 77,
) -> str:

    image = image.convert("RGB")

    prompt = (
        "USER: <image>\n"
        f"{LLAVA_PROMPT}\n"
        "ASSISTANT:"
    )

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt",
    ).to(model.device)

    if "pixel_values" in inputs:

        inputs["pixel_values"] = inputs["pixel_values"].to(
            next(model.parameters()).dtype
        )

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
        pad_token_id=processor.tokenizer.eos_token_id,
    )

    input_len = inputs["input_ids"].shape[1]

    new_ids = output_ids[:, input_len:]

    caption = processor.tokenizer.decode(
        new_ids[0],
        skip_special_tokens=True
    ).strip()

    for prefix in ["ASSISTANT:", "assistant:"]:

        if caption.startswith(prefix):
            caption = caption[len(prefix):].strip()

    return caption


def extract_frame(video_path: str, frame_idx: int):

    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_idx >= total_frames:
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    ret, frame = cap.read()

    cap.release()

    if not ret or frame is None:
        return None

    return Image.fromarray(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    )


def find_video(video_dir: str, video_name: str):

    if not video_dir or not os.path.isdir(video_dir):
        return None

    for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]:

        path = os.path.join(video_dir, video_name + ext)

        if os.path.exists(path):
            return path

    for root, _, files in os.walk(video_dir):

        for f in files:

            stem, sfx = os.path.splitext(f)

            if stem == video_name and sfx.lower() in (
                ".mp4",
                ".avi",
                ".mov",
                ".mkv",
                ".webm",
            ):
                return os.path.join(root, f)

    return None


def get_video_frame_count(video_path):

    cap = cv2.VideoCapture(video_path)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.release()

    return total


def main(cfg):

    os.makedirs(cfg["caption_dir"], exist_ok=True)

    model, processor = load_llava(
        cfg["llava_model"],
        cfg["load_in_4bit"]
    )

    with h5py.File(cfg["h5_path"], "r") as hf:

        video_keys = sorted(hf.keys())

    print(f"\nProcessing {len(video_keys)} videos …")

    for vkey in tqdm(video_keys, desc="Videos"):

        out_path = os.path.join(
            cfg["caption_dir"],
            f"{vkey}.json"
        )

        if os.path.exists(out_path):

            try:

                with open(out_path, "r") as fp:
                    existing = json.load(fp)

                if len(existing.get("captions", {})) > 0:

                    tqdm.write(
                        f"  [{vkey}] captions already exist — skipping."
                    )

                    continue

            except Exception:
                pass

        vid_name = SUMME_MAPPING.get(vkey, vkey)

        video_path = find_video(
            cfg.get("raw_video_dir", ""),
            vid_name
        )

        if video_path is not None:

            n_frames = get_video_frame_count(video_path)

            # sample every 30th frame
            picks = np.arange(0, n_frames, 30)

        else:

            tqdm.write(
                f"  WARNING: video file not found for '{vid_name}'. "
                "Using blank placeholder images."
            )

            n_frames = 30
            picks = np.arange(n_frames)

        captions = {}

        for global_idx in tqdm(
            picks,
            desc=vkey,
            leave=False
        ):

            frame_idx = int(global_idx)

            if video_path is not None:

                img = extract_frame(
                    video_path,
                    frame_idx
                )

            else:

                img = None

            if img is None:

                img = Image.fromarray(
                    np.full((224, 224, 3), 200, dtype=np.uint8)
                )

            try:

                caption = caption_frame(
                    img,
                    model,
                    processor
                )
                print(f"Processing {vid_name} frame {frame_idx}")

                captions[str(frame_idx)] = caption

            except Exception as e:

                print(
                    f"\nSkipping frame {frame_idx} "
                    f"of {vid_name}: {e}"
                )

                # torch.cuda.empty_cache()

                continue

        with open(out_path, "w") as fp:

            json.dump(
                {
                    "video_name": vid_name,
                    "picks": picks.tolist(),
                    "captions": captions,
                },
                fp,
                indent=2,
            )

        tqdm.write(
            f"  [{vkey}] {len(captions)} captions saved."
        )

    print("\nCaption generation complete.")
    print(f"Captions saved to: {cfg['caption_dir']}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/summe.yaml"
    )

    args = parser.parse_args()

    cfg = load_config(args.config)

    main(cfg)
