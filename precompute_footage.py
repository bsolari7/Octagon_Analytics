"""Pre-compute YOLO Pose results for the featured footage case studies.

Run once from the project folder (and again after changing a featured video):

    python precompute_footage.py

The Footage analysis page loads these files instantly when the featured case is
analyzed with the matching settings, so YOLO does not run live during a demo.
Any other settings, and uploaded clips, still run YOLO in the app.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd

from video_analysis import analyze_fight_video

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "derived" / "featured"
TRACK_FPS = 10  # keep equal to TRACK_FPS in app.py
FEATURED_VIDEOS = [
    "assets/videos/kasanganay_vs_buckley_2020-10-10.mp4",
    "assets/videos/adesanya_vs_pereira_2022-11-12.mp4",
]
# (samples per second, maximum seconds, detection confidence) -- the page defaults first.
SETTINGS = [(2, 60, 0.5)]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for video_path in FEATURED_VIDEOS:
        source = ROOT / video_path
        for sample, duration, confidence in SETTINGS:
            target = OUTPUT / f"{source.stem}__s{sample}_d{duration}_c{confidence}_t{TRACK_FPS}.joblib"
            started = time.time()
            result = analyze_fight_video(
                source.read_bytes(), source.suffix, sample, duration, confidence,
                video_id=source.stem, track_fps=TRACK_FPS,
            )
            # Plain Python values only, so the file loads under any pandas/numpy version.
            portable = {key: value.to_dict(orient="list") if isinstance(value, pd.DataFrame)
                        else int(value) if isinstance(value, int) and not isinstance(value, bool)
                        else float(value) if isinstance(value, float)
                        else value for key, value in result.items()}
            portable["_frames"] = [key for key, value in result.items() if isinstance(value, pd.DataFrame)]
            joblib.dump(portable, target, compress=3)
            print(f"{target.relative_to(ROOT)}  ({time.time() - started:.0f} s, "
                  f"{target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
