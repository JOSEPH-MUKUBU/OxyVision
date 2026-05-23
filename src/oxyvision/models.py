from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    deltas = np.diff(y_pred) if y_pred.size > 1 else np.array([0.0], dtype=np.float64)

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "stability_delta_std": float(np.std(deltas)),
        "within_2pts": float(np.mean(np.abs(y_true - y_pred) <= 2.0)),
        "within_3pts": float(np.mean(np.abs(y_true - y_pred) <= 3.0)),
    }


def compare_predictions(y_true: np.ndarray, pred_a1: np.ndarray, pred_a2: np.ndarray) -> Dict[str, Dict[str, float]]:
    return {
        "approach1_no_constraints": regression_metrics(y_true, pred_a1),
        "approach2_physio_constraints": regression_metrics(y_true, pred_a2),
    }


class Approach1DataDriven:
    def __init__(self, random_state: int = 42) -> None:
        self.model = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=300,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(x, y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def save(self, out_path: str | Path) -> None:
        joblib.dump(self.model, out_path)

    @classmethod
    def load(cls, model_path: str | Path) -> "Approach1DataDriven":
        obj = cls()
        obj.model = joblib.load(model_path)
        return obj


class Approach2PhysioConstrained:
    def __init__(
        self,
        min_spo2: float = 80.0,
        max_spo2: float = 100.0,
        smooth_alpha: float = 0.65,
        max_delta_per_step: float = 1.2,
        quality_threshold: float = 2.0,
    ) -> None:
        self.min_spo2 = min_spo2
        self.max_spo2 = max_spo2
        self.smooth_alpha = smooth_alpha
        self.max_delta_per_step = max_delta_per_step
        self.quality_threshold = quality_threshold
        self.base_model = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=1.5)),
            ]
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.base_model.fit(x, y)

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        return self.base_model.predict(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        raw = self.predict_raw(x)
        return np.clip(raw, self.min_spo2, self.max_spo2)

    def predict_sequence(self, x: np.ndarray, quality: Optional[np.ndarray] = None) -> np.ndarray:
        raw = self.predict_raw(x)
        clipped = np.clip(raw, self.min_spo2, self.max_spo2)
        if clipped.size == 0:
            return clipped

        out = np.empty_like(clipped)
        out[0] = clipped[0]
        baseline = 97.0

        for i in range(1, clipped.size):
            target = clipped[i]
            if quality is not None:
                q = float(quality[i]) if np.isfinite(quality[i]) else 0.0
                if q < self.quality_threshold:
                    target = 0.8 * out[i - 1] + 0.2 * baseline

            smoothed = self.smooth_alpha * target + (1.0 - self.smooth_alpha) * out[i - 1]
            delta = np.clip(
                smoothed - out[i - 1],
                -self.max_delta_per_step,
                self.max_delta_per_step,
            )
            out[i] = np.clip(out[i - 1] + delta, self.min_spo2, self.max_spo2)

        return out

    def save(self, out_path: str | Path) -> None:
        payload = {
            "base_model": self.base_model,
            "params": {
                "min_spo2": self.min_spo2,
                "max_spo2": self.max_spo2,
                "smooth_alpha": self.smooth_alpha,
                "max_delta_per_step": self.max_delta_per_step,
                "quality_threshold": self.quality_threshold,
            },
        }
        joblib.dump(payload, out_path)

    @classmethod
    def load(cls, model_path: str | Path) -> "Approach2PhysioConstrained":
        payload = joblib.load(model_path)
        params = payload["params"]
        obj = cls(**params)
        obj.base_model = payload["base_model"]
        return obj
