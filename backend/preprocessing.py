from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import mediapipe as mp
import numpy as np


MOUTH_LANDMARK_IDS = [
    61,
    146,
    91,
    181,
    84,
    17,
    314,
    405,
    321,
    375,
    291,
    308,
    78,
    95,
    88,
    178,
    87,
    14,
    317,
    402,
    318,
    324,
]


@dataclass
class LipSequence:
    frames: List[np.ndarray]
    fps: float


class LipPreprocessor:
    def __init__(self, target_size: int = 96, max_frames: int = 75) -> None:
        self.target_size = target_size
        self.max_frames = max_frames
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract_lip_sequence(self, video_path: Path) -> LipSequence:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        lip_frames: List[np.ndarray] = []

        while cap.isOpened() and len(lip_frames) < self.max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            mouth_crop = self._extract_mouth_crop(frame)
            if mouth_crop is not None:
                lip_frames.append(mouth_crop)

        cap.release()

        if not lip_frames:
            raise ValueError("Could not detect lips in the provided video.")

        return LipSequence(frames=lip_frames, fps=fps)

    def _extract_mouth_crop(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        if not results.multi_face_landmarks:
            return None

        h, w, _ = frame_bgr.shape
        face_landmarks = results.multi_face_landmarks[0].landmark

        points = []
        for idx in MOUTH_LANDMARK_IDS:
            pt = face_landmarks[idx]
            points.append((int(pt.x * w), int(pt.y * h)))

        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        x_min, x_max = max(min(xs) - 12, 0), min(max(xs) + 12, w)
        y_min, y_max = max(min(ys) - 12, 0), min(max(ys) + 12, h)

        crop = frame_bgr[y_min:y_max, x_min:x_max]
        if crop.size == 0:
            return None

        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(crop_gray, (self.target_size, self.target_size))
        norm = resized.astype(np.float32) / 255.0
        return norm


def sequence_features(seq: LipSequence) -> np.ndarray:
    frames = np.stack(seq.frames, axis=0)
    temporal_diff = np.diff(frames, axis=0)

    motion_energy = float(np.mean(np.abs(temporal_diff))) if len(frames) > 1 else 0.0
    brightness = float(np.mean(frames))
    contrast = float(np.std(frames))
    length_norm = min(len(frames) / 75.0, 1.0)

    return np.array([motion_energy, brightness, contrast, length_norm], dtype=np.float32)
