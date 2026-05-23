from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.signal import periodogram
from scipy.stats import kurtosis, skew


BASE_FEATURE_COLUMNS = [
    "mean",
    "std",
    "rms",
    "p2p",
    "skew",
    "kurtosis",
    "zcr",
    "dominant_hz",
    "dominant_bpm",
    "band_power",
    "spectral_entropy",
    "snr",
]

CONTEXT_FEATURE_COLUMNS = ["motion_index", "global_snr"]
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + CONTEXT_FEATURE_COLUMNS


def _segment_stats(segment: np.ndarray, fps: float) -> Dict[str, float]:
    eps = 1e-8
    freq, power = periodogram(segment, fs=fps)
    band = (freq >= 0.7) & (freq <= 3.5)
    bf = freq[band]
    bp = power[band]

    if bp.size == 0:
        dominant_hz = 0.0
        peak_power = 0.0
        band_power = 0.0
        snr = 0.0
        spectral_entropy = 0.0
    else:
        peak_idx = int(np.argmax(bp))
        dominant_hz = float(bf[peak_idx])
        peak_power = float(bp[peak_idx])
        band_power = float(np.sum(bp))
        noise = float(np.mean(np.delete(bp, peak_idx))) if bp.size > 1 else eps
        snr = peak_power / (noise + eps)
        pnorm = bp / (np.sum(bp) + eps)
        spectral_entropy = float(-np.sum(pnorm * np.log(pnorm + eps)))

    zcr = float(np.mean(np.diff(np.signbit(segment)).astype(np.float64)))
    return {
        "mean": float(np.mean(segment)),
        "std": float(np.std(segment)),
        "rms": float(np.sqrt(np.mean(segment ** 2))),
        "p2p": float(np.max(segment) - np.min(segment)),
        "skew": float(skew(segment, bias=False)) if segment.size > 3 else 0.0,
        "kurtosis": float(kurtosis(segment, fisher=True, bias=False)) if segment.size > 3 else 0.0,
        "zcr": zcr,
        "dominant_hz": dominant_hz,
        "dominant_bpm": dominant_hz * 60.0,
        "band_power": band_power,
        "spectral_entropy": spectral_entropy,
        "snr": snr,
    }


def compute_window_features(
    signal: np.ndarray,
    fps: float,
    window_sec: float = 8.0,
    step_sec: float = 2.0,
    extra_features: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    signal = np.asarray(signal, dtype=np.float64)
    extra_features = extra_features or {}

    if signal.size == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS + ["t_start", "t_end"])

    window = max(1, int(round(window_sec * fps)))
    step = max(1, int(round(step_sec * fps)))

    starts = list(range(0, max(1, signal.size - window + 1), step))
    if not starts:
        starts = [0]

    rows = []
    for start in starts:
        end = min(start + window, signal.size)
        seg = signal[start:end]
        if seg.size < 8:
            continue
        row = _segment_stats(seg, fps=fps)
        row["t_start"] = float(start / fps)
        row["t_end"] = float(end / fps)
        for col in CONTEXT_FEATURE_COLUMNS:
            row[col] = float(extra_features.get(col, np.nan))
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS + ["t_start", "t_end"])

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[FEATURE_COLUMNS + ["t_start", "t_end"]]
