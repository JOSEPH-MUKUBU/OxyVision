from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from oxyvision.pipeline import train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate OxyVision Defi 4 prototype.")
    parser.add_argument("--metadata", required=True, help="CSV metadata file with video_path and spo2.")
    parser.add_argument("--videos-dir", default=".", help="Root dir for relative video paths.")
    parser.add_argument("--out", default="outputs/exp01", help="Output directory.")
    parser.add_argument("--window-sec", type=float, default=8.0, help="Sliding window size in seconds.")
    parser.add_argument("--step-sec", type=float, default=2.0, help="Sliding step in seconds.")
    parser.add_argument("--fps-hint", type=float, default=30.0, help="Fallback FPS when metadata is missing.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Test split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = train_and_evaluate(
        metadata_csv=args.metadata,
        videos_dir=args.videos_dir,
        out_dir=args.out,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        fps_hint=args.fps_hint,
        test_size=args.test_size,
        random_state=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
