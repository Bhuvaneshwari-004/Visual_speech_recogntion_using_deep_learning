from __future__ import annotations

from pathlib import Path

from .model import LipReadingModel, Prediction
from .preprocessing import LipPreprocessor, sequence_features


class InferenceEngine:
    def __init__(self, model_dir: Path) -> None:
        self.preprocessor = LipPreprocessor()
        self.model = LipReadingModel(model_dir=model_dir)

    def infer_video(self, video_path: Path) -> Prediction:
        sequence = self.preprocessor.extract_lip_sequence(video_path)
        feats = sequence_features(sequence)
        return self.model.predict(feats)