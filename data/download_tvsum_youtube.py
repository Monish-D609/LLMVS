"""
Downloads TVSum videos from YouTube using yt-dlp.
The 50 YouTube video IDs are from the official TVSum paper/repo.

Usage:
    pip install yt-dlp
    python data/download_tvsum_youtube.py
"""

import os
import subprocess
import sys
from pathlib import Path

TVSUM_VIDEO_IDS = [
    "0tmA_C6XwfM", "37rzWOKLERg", "41fqiKkxJpY", "4wU_LUjG5Ic",
    "6AGUMULSARk", "7aR46asWeQM", "7gCMaFGZqyo", "8KxxTkPzl-0",
    "91IHQYk1IQM", "9Myc1Q_m-M8", "AwmHb44_ouw", "B6xfMqBV7CE",
    "byxOvuiIJV0", "c3Pld6p5aSs", "cjibtmSLxQ4", "eQu1rNs0an0",
    "EYqVtI9YWJA", "gzDbaEs1Rlg", "HT5vyqe0Xaw", "iVt07TCkFM0",
    "JKpqYvAdIsw", "JyAtho3CgHo", "kLxoNp-UchI", "LRw_obCPUt8",
    "LVF_1FBhGQM", "lXBnnUMPvCo", "M8MuTZSRCpE", "NyBmCxDoHJU",
    "o0TK93BKA_Y", "OEmGBbfHkIE", "oDXZc0tZe04", "OqxHVN4L6K4",
    "PJrm840pAUI", "pMCaP6s4_M0", "Qqg4jw4QXRI", "RGiTM_RMDkk",
    "RoIfMIiKoYE", "Se3oxnaPsz0", "SKbLLwN6MIQ", "SKDn8VPl4m0",
    "ssk_xNPEOVs", "TSB0iR1zFQQ", "uGu_10sucQo", "vdmoEJ5YbrQ",
    "VkIzGatusxg", "WG0MBPpPC6I", "wyCd0sgGDOs", "xmEERLqJ2kU",
    "XzYM3PfTM4w", "yrJJGe9KXaY",
]

OUT_DIR = Path(__file__).parent.parent / "datasets" / "tvsum_videos"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Check yt-dlp
    try:
        subprocess.check_call(["yt-dlp", "--version"],
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("yt-dlp not found. Installing ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "yt-dlp"])

    failed = []
    for i, vid_id in enumerate(TVSUM_VIDEO_IDS):
        out_path = OUT_DIR / f"{vid_id}.mp4"
        if out_path.exists():
            print(f"  [{i+1:02d}/50] {vid_id} already downloaded — skip.")
            continue

        print(f"  [{i+1:02d}/50] Downloading {vid_id} ...")
        cmd = [
            "yt-dlp",
            f"https://www.youtube.com/watch?v={vid_id}",
            "-f", "bestvideo[ext=mp4][height<=480]+bestaudio[ext=m4a]/best[ext=mp4][height<=480]/best",
            "-o", str(OUT_DIR / "%(id)s.%(ext)s"),
            "--no-playlist",
            "--quiet",
            "--no-warnings",
            "--retries", "3",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"    ⚠ Failed: {result.stderr.strip()[:120]}")
            failed.append(vid_id)
        else:
            print(f"    ✓ Done")

    count = len(list(OUT_DIR.glob("*.mp4")))
    print(f"\nDownloaded {count}/50 TVSum videos to {OUT_DIR}")
    if failed:
        print(f"Failed ({len(failed)}): {failed}")
        print("Note: Some videos may have been removed from YouTube.")
        print("The h5 file still contains all annotations; only caption")
        print("generation requires raw videos.")


if __name__ == "__main__":
    main()
