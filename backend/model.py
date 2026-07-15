from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn


@dataclass
class Prediction:
    text: str
    confidence: float
    model_name: str


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LipReadingModel:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.joblib_path = model_dir / "lip_reader.joblib"
        self.torch_path = model_dir / "lip_reader.pt"

        self._model = None
        self._torch_model: MLPClassifier | None = None
        self._idx_to_label: dict[int, str] = {}

        if self.torch_path.exists():
            self._load_torch_model()
        elif self.joblib_path.exists():
            self._model = joblib.load(self.joblib_path)

    def _load_torch_model(self) -> None:
        payload = torch.load(self.torch_path, map_location="cpu")
        input_dim = int(payload["input_dim"])
        idx_to_label_raw = payload["idx_to_label"]
        self._idx_to_label = {int(k): str(v) for k, v in idx_to_label_raw.items()}

        model = MLPClassifier(input_dim=input_dim, num_classes=len(self._idx_to_label))
        model.load_state_dict(payload["state_dict"])
        model.eval()
        self._torch_model = model

    def predict(self, features: np.ndarray) -> Prediction:
        if self._torch_model is not None:
            x = torch.tensor(features.reshape(1, -1), dtype=torch.float32)
            with torch.no_grad():
                logits = self._torch_model(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

            idx = int(np.argmax(probs))
            label = self._idx_to_label.get(idx, str(idx))
            conf = float(probs[idx])
            return Prediction(text=label, confidence=conf, model_name="trained-pytorch")

        if self._model is not None:
            probs = self._model.predict_proba(features.reshape(1, -1))[0]
            idx = int(np.argmax(probs))
            label = str(self._model.classes_[idx])
            conf = float(probs[idx])
            return Prediction(text=label, confidence=conf, model_name="trained-joblib")

        # Heuristic fallback for demo mode when no trained weights are available.
        motion_energy, brightness, contrast, length_norm = features.tolist()

        if motion_energy > 0.13 and contrast > 0.20:
            label = "hello"
            conf = 0.58
        elif motion_energy < 0.06 and length_norm < 0.45:
            label = "yes"
            conf = 0.52
        elif motion_energy < 0.07 and length_norm >= 0.45:
            label = "no"
            conf = 0.50
        elif brightness > 0.56:
            label = "thanks"
            conf = 0.49
        else:
            label = "please"
            conf = 0.47

        return Prediction(text=label, confidence=conf, model_name="heuristic-baseline")