from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.signal import butter, filtfilt, periodogram


@dataclass
class RPPGExtractionResult:
    timestamps: np.ndarray
    rgb_trace: np.ndarray
    bvp: np.ndarray
    fps: float
    motion_index: float
    snr: float
    dominant_bpm: float


def _bandpass(signal: np.ndarray, fps: float, low_hz: float = 0.7, high_hz: float = 3.5) -> np.ndarray:
    if signal.size < 8:
        return signal
    nyquist = 0.5 * fps
    low = max(low_hz / nyquist, 1e-5)
    high = min(high_hz / nyquist, 0.99999)
    if low >= high:
        return signal
    b, a = butter(N=3, Wn=[low, high], btype="band")
    return filtfilt(b, a, signal)


def _estimate_snr_and_bpm(signal: np.ndarray, fps: float) -> Tuple[float, float]:
    freq, power = periodogram(signal, fs=fps)
    band = (freq >= 0.7) & (freq <= 3.5)
    if not np.any(band):
        return 0.0, 0.0

    bf = freq[band]
    bp = power[band]
    if bp.size == 0:
        return 0.0, 0.0

    peak_idx = int(np.argmax(bp))
    peak_power = float(bp[peak_idx])
    noise_power = float(np.mean(np.delete(bp, peak_idx))) if bp.size > 1 else 1e-8
    snr = peak_power / (noise_power + 1e-8)
    bpm = float(bf[peak_idx] * 60.0)
    return snr, bpm


class FaceRPPGExtractor:
    def __init__(
        self,
        fps_hint: float = 30.0,
        detect_every: int = 5,
        face_scale_factor: float = 1.1,
        face_min_neighbors: int = 5,
    ) -> None:
        self.fps_hint = fps_hint
        self.detect_every = detect_every
        self.face_scale_factor = face_scale_factor
        self.face_min_neighbors = face_min_neighbors
        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    @staticmethod
    def _largest_face(faces: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if faces is None or len(faces) == 0:
            return None
        areas = faces[:, 2] * faces[:, 3]
        best = int(np.argmax(areas))
        x, y, w, h = faces[best]
        return int(x), int(y), int(w), int(h)

    @staticmethod
    def _forehead_roi(face_box: Tuple[int, int, int, int], shape_hw: Tuple[int, int]) -> Tuple[int, int, int, int]:
        h_img, w_img = shape_hw
        x, y, w, h = face_box
        fx = x + int(0.25 * w)
        fw = int(0.5 * w)
        fy = y + int(0.12 * h)
        fh = int(0.18 * h)

        fx = max(0, min(fx, w_img - 1))
        fy = max(0, min(fy, h_img - 1))
        fw = max(1, min(fw, w_img - fx))
        fh = max(1, min(fh, h_img - fy))
        return fx, fy, fw, fh

    @staticmethod
    def _chrom(rgb_trace: np.ndarray) -> np.ndarray:
        eps = 1e-8
        rgb_norm = rgb_trace / (np.mean(rgb_trace, axis=0, keepdims=True) + eps) - 1.0
        r, g, b = rgb_norm[:, 0], rgb_norm[:, 1], rgb_norm[:, 2]
        x = 3.0 * r - 2.0 * g
        y = 1.5 * r + g - 1.5 * b
        alpha = np.std(x) / (np.std(y) + eps)
        s = x - alpha * y
        s = (s - np.mean(s)) / (np.std(s) + eps)
        return s

    def extract_from_video(self, video_path: str | Path) -> RPPGExtractionResult:
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 1e-3:
            fps = self.fps_hint

        rgb_samples = []
        timestamps = []
        motion_values = []
        last_face = None
        frame_idx = 0
        last_gray_roi = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h_img, w_img = frame_gray.shape

            if frame_idx % self.detect_every == 0 or last_face is None:
                faces = self.face_detector.detectMultiScale(
                    frame_gray,
                    scaleFactor=self.face_scale_factor,
                    minNeighbors=self.face_min_neighbors,
                    minSize=(80, 80),
                )
                largest = self._largest_face(faces)
                if largest is not None:
                    last_face = largest

            if last_face is None:
                frame_idx += 1
                continue

            fx, fy, fw, fh = self._forehead_roi(last_face, (h_img, w_img))
            roi_rgb = frame_rgb[fy : fy + fh, fx : fx + fw]
            roi_gray = frame_gray[fy : fy + fh, fx : fx + fw]
            if roi_rgb.size == 0 or roi_gray.size == 0:
                frame_idx += 1
                continue

            rgb_mean = roi_rgb.reshape(-1, 3).mean(axis=0)
            rgb_samples.append(rgb_mean)
            timestamps.append(frame_idx / fps)

            if last_gray_roi is not None and roi_gray.shape == last_gray_roi.shape:
                motion = np.mean(np.abs(roi_gray.astype(np.float32) - last_gray_roi.astype(np.float32)))
                motion_values.append(float(motion))
            last_gray_roi = roi_gray.copy()
            frame_idx += 1

        cap.release()

        if len(rgb_samples) < max(32, int(4.0 * fps)):
            raise RuntimeError("Signal trop court pour extraire un rPPG stable.")

        rgb_trace = np.asarray(rgb_samples, dtype=np.float64)
        timestamps_arr = np.asarray(timestamps, dtype=np.float64)
        bvp = self._chrom(rgb_trace)
        bvp = _bandpass(bvp, fps=fps)
        snr, dominant_bpm = _estimate_snr_and_bpm(bvp, fps=fps)
        motion_index = float(np.mean(motion_values)) if motion_values else 0.0

        return RPPGExtractionResult(
            timestamps=timestamps_arr,
            rgb_trace=rgb_trace,
            bvp=bvp,
            fps=fps,
            motion_index=motion_index,
            snr=snr,
            dominant_bpm=dominant_bpm,
        )
