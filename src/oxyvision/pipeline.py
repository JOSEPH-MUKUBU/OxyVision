from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .features import FEATURE_COLUMNS, compute_window_features
from .models import Approach1DataDriven, Approach2PhysioConstrained, compare_predictions
from .rppg import FaceRPPGExtractor


TARGET_COLUMN = "y_spo2"
GROUP_COLUMN = "group_id"
META_COLUMNS = [TARGET_COLUMN, GROUP_COLUMN, "video_path", "t_start", "t_end"]


def _resolve_video_path(video_path: str, videos_dir: str | Path) -> Path:
    path = Path(video_path)
    if path.is_absolute():
        return path
    return Path(videos_dir) / path


def _load_metadata(metadata_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(metadata_csv)
    required = {"video_path", "spo2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans metadata: {sorted(missing)}")
    if "subject_id" not in df.columns:
        df["subject_id"] = [f"subject_{i}" for i in range(len(df))]
    return df


def build_window_dataset(
    metadata_csv: str | Path,
    videos_dir: str | Path,
    window_sec: float = 8.0,
    step_sec: float = 2.0,
    fps_hint: float = 30.0,
) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    metadata = _load_metadata(metadata_csv)
    extractor = FaceRPPGExtractor(fps_hint=fps_hint)

    dataset_parts = []
    failures: List[Dict[str, str]] = []

    for idx, row in metadata.iterrows():
        video_path = _resolve_video_path(str(row["video_path"]), videos_dir)
        group_id = str(row["subject_id"])
        y_spo2 = float(row["spo2"])

        try:
            result = extractor.extract_from_video(video_path)
            features = compute_window_features(
                signal=result.bvp,
                fps=result.fps,
                window_sec=window_sec,
                step_sec=step_sec,
                extra_features={
                    "motion_index": result.motion_index,
                    "global_snr": result.snr,
                },
            )

            if features.empty:
                raise RuntimeError("Aucune fenetre valide extraite.")

            features[TARGET_COLUMN] = y_spo2
            features[GROUP_COLUMN] = group_id
            features["video_path"] = str(video_path)
            dataset_parts.append(features)
        except Exception as exc:
            failures.append(
                {
                    "row_index": str(idx),
                    "video_path": str(video_path),
                    "error": str(exc),
                }
            )

    if not dataset_parts:
        details = "; ".join(f"{f['video_path']} -> {f['error']}" for f in failures)
        raise RuntimeError(f"Echec extraction sur toutes les videos. Details: {details}")

    dataset = pd.concat(dataset_parts, ignore_index=True)
    return dataset, failures


def _split_indices(df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    groups = df[GROUP_COLUMN].astype(str).to_numpy()
    idx = np.arange(len(df))
    if len(np.unique(groups)) > 1:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(idx, groups=groups))
        return train_idx, test_idx
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=random_state)
    return train_idx, test_idx


def train_and_evaluate(
    metadata_csv: str | Path,
    videos_dir: str | Path,
    out_dir: str | Path,
    window_sec: float = 8.0,
    step_sec: float = 2.0,
    fps_hint: float = 30.0,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Dict[str, object]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset, failures = build_window_dataset(
        metadata_csv=metadata_csv,
        videos_dir=videos_dir,
        window_sec=window_sec,
        step_sec=step_sec,
        fps_hint=fps_hint,
    )

    for col in FEATURE_COLUMNS:
        if col not in dataset.columns:
            dataset[col] = np.nan

    train_idx, test_idx = _split_indices(dataset, test_size=test_size, random_state=random_state)
    train_df = dataset.iloc[train_idx].copy().reset_index(drop=True)
    test_df = dataset.iloc[test_idx].copy().reset_index(drop=True)

    x_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    x_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.float64)

    model_a1 = Approach1DataDriven(random_state=random_state)
    model_a1.fit(x_train, y_train)
    pred_a1 = model_a1.predict(x_test)

    model_a2 = Approach2PhysioConstrained()
    model_a2.fit(x_train, y_train)

    pred_a2 = np.zeros_like(pred_a1)
    for _, gdf in test_df.groupby(GROUP_COLUMN):
        ordered_idx = gdf.sort_values("t_start").index.to_numpy()
        xg = test_df.loc[ordered_idx, FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        q = test_df.loc[ordered_idx, "snr"].to_numpy(dtype=np.float64) if "snr" in test_df.columns else None
        pg = model_a2.predict_sequence(xg, quality=q)
        pred_a2[ordered_idx] = pg

    metrics = compare_predictions(y_true=y_test, pred_a1=pred_a1, pred_a2=pred_a2)
    summary = {
        "n_windows_total": int(len(dataset)),
        "n_windows_train": int(len(train_df)),
        "n_windows_test": int(len(test_df)),
        "failed_videos": failures,
        "metrics": metrics,
    }

    predictions = test_df[META_COLUMNS].copy()
    predictions["y_true"] = y_test
    predictions["pred_a1"] = pred_a1
    predictions["pred_a2"] = pred_a2

    model_a1.save(out_dir / "model_a1.joblib")
    model_a2.save(out_dir / "model_a2.joblib")
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    dataset.to_csv(out_dir / "dataset_windows.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
