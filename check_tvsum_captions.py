import os
import json
from collections import Counter

CAPTION_DIR = "datasets/tvsum_captions"

GRAY_CAPTION = "A gray background with a white sky."

good_videos = []
bad_videos = []
empty_videos = []

print("=" * 80)
print("TVSUM CAPTION QUALITY CHECK")
print("=" * 80)

for filename in sorted(os.listdir(CAPTION_DIR)):

    if not filename.endswith(".json"):
        continue

    filepath = os.path.join(CAPTION_DIR, filename)

    try:
        with open(filepath, "r") as f:
            data = json.load(f)

        captions = list(data.get("captions", {}).values())

        # Empty caption file
        if len(captions) == 0:
            empty_videos.append(filename)
            continue

        unique_captions = len(set(captions))

        gray_count = sum(
            c.strip() == GRAY_CAPTION
            for c in captions
        )

        gray_ratio = gray_count / len(captions)

        # Mark as bad if:
        # 1. More than 90% are gray-background captions
        # OR
        # 2. All captions are identical
        if gray_ratio >= 0.90 or unique_captions == 1:

            bad_videos.append({
                "file": filename,
                "video_name": data.get("video_name", "UNKNOWN"),
                "total": len(captions),
                "unique": unique_captions,
                "gray": gray_count
            })

        else:

            good_videos.append({
                "file": filename,
                "video_name": data.get("video_name", "UNKNOWN"),
                "total": len(captions),
                "unique": unique_captions,
                "gray": gray_count
            })

    except Exception as e:
        print(f"ERROR reading {filename}: {e}")

print("\nSUMMARY")
print("-" * 80)
print(f"GOOD VIDEOS : {len(good_videos)}")
print(f"BAD VIDEOS  : {len(bad_videos)}")
print(f"EMPTY FILES : {len(empty_videos)}")

print("\nBAD VIDEOS")
print("-" * 80)

for item in bad_videos:
    print(
        f"{item['file']:15s} | "
        f"unique={item['unique']:3d} | "
        f"gray={item['gray']:3d}/{item['total']:3d} | "
        f"{item['video_name']}"
    )

print("\nEMPTY FILES")
print("-" * 80)

for f in empty_videos:
    print(f)

print("\nTOP GOOD VIDEOS")
print("-" * 80)

for item in sorted(
    good_videos,
    key=lambda x: x["unique"],
    reverse=True
)[:10]:

    print(
        f"{item['file']:15s} | "
        f"unique={item['unique']:3d} | "
        f"gray={item['gray']:3d}/{item['total']:3d}"
    )