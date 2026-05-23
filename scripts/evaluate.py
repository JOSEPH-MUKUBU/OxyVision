from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from oxyvision.models import compare_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate prediction CSV (y_true, pred_a1, pred_a2).")
    parser.add_argument("--predictions", required=True, help="Path to predictions.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.predictions)
    required = {"y_true", "pred_a1", "pred_a2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    y_true = df["y_true"].to_numpy(dtype=np.float64)
    pred_a1 = df["pred_a1"].to_numpy(dtype=np.float64)
    pred_a2 = df["pred_a2"].to_numpy(dtype=np.float64)
    metrics = compare_predictions(y_true, pred_a1, pred_a2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
