from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from oxyvision.features import FEATURE_COLUMNS, compute_window_features
from oxyvision.models import Approach1DataDriven, Approach2PhysioConstrained
from oxyvision.rppg import FaceRPPGExtractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict SpO2 from one face video.")
    parser.add_argument("--video", required=True, help="Video path.")
    parser.add_argument("--model-a1", required=True, help="Path to model_a1.joblib.")
    parser.add_argument("--model-a2", required=True, help="Path to model_a2.joblib.")
    parser.add_argument("--out", default="outputs/inference.csv", help="Output CSV path.")
    parser.add_argument("--window-sec", type=float, default=8.0)
    parser.add_argument("--step-sec", type=float, default=2.0)
    parser.add_argument("--fps-hint", type=float, default=30.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extractor = FaceRPPGExtractor(fps_hint=args.fps_hint)
    result = extractor.extract_from_video(args.video)

    features = compute_window_features(
        signal=result.bvp,
        fps=result.fps,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        extra_features={"motion_index": result.motion_index, "global_snr": result.snr},
    )
    x = features[FEATURE_COLUMNS].to_numpy(dtype=float)

    model_a1 = Approach1DataDriven.load(args.model_a1)
    model_a2 = Approach2PhysioConstrained.load(args.model_a2)

    pred_a1 = model_a1.predict(x)
    quality = features["snr"].to_numpy(dtype=float) if "snr" in features.columns else None
    pred_a2 = model_a2.predict_sequence(x, quality=quality)

    out_df = features[["t_start", "t_end"]].copy()
    out_df["pred_a1"] = pred_a1
    out_df["pred_a2"] = pred_a2
    out_df["video_path"] = str(args.video)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    summary = pd.DataFrame(
        [
            {
                "video_path": str(args.video),
                "mean_spo2_a1": float(out_df["pred_a1"].mean()),
                "mean_spo2_a2": float(out_df["pred_a2"].mean()),
                "global_snr": float(result.snr),
                "motion_index": float(result.motion_index),
            }
        ]
    )
    print(summary.to_string(index=False))
    print(f"\nSaved predictions to: {out_path}")


if __name__ == "__main__":
    main()
