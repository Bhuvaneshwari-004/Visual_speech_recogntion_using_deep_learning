
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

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


def extract_features(video_path: Path, target_size: int = 96, max_frames: int = 75) -> np.ndarray:
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(str(video_path))
    frames: List[np.ndarray] = []

    while cap.isOpened() and len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        if not results.multi_face_landmarks:
            continue

        h, w, _ = frame.shape
        landmarks = results.multi_face_landmarks[0].landmark
        pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in MOUTH_LANDMARK_IDS]

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]

        x_min, x_max = max(min(xs) - 12, 0), min(max(xs) + 12, w)
        y_min, y_max = max(min(ys) - 12, 0), min(max(ys) + 12, h)
        crop = frame[y_min:y_max, x_min:x_max]
        if crop.size == 0:
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (target_size, target_size)).astype(np.float32) / 255.0
        frames.append(resized)

    cap.release()
    face_mesh.close()

    if not frames:
        raise ValueError(f"No lips detected in {video_path}")

    arr = np.stack(frames, axis=0)
    diff = np.diff(arr, axis=0)

    motion_energy = float(np.mean(np.abs(diff))) if len(arr) > 1 else 0.0
    brightness = float(np.mean(arr))
    contrast = float(np.std(arr))
    length_norm = min(len(arr) / 75.0, 1.0)
    return np.array([motion_energy, brightness, contrast, length_norm], dtype=np.float32)


class FeatureDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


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


def collect_dataset(dataset_dir: Path) -> Tuple[np.ndarray, np.ndarray, Dict[int, str]]:
    x_list: List[np.ndarray] = []
    y_list: List[int] = []

    labels = sorted([p.name for p in dataset_dir.iterdir() if p.is_dir()])
    if not labels:
        raise ValueError("Dataset directory has no label subfolders.")

    idx_to_label = {i: lbl for i, lbl in enumerate(labels)}

    for idx, label in idx_to_label.items():
        label_dir = dataset_dir / label
        videos = [
            p
            for p in label_dir.rglob("*")
            if p.suffix.lower() in {".mp4", ".mov", ".avi", ".webm", ".mkv"}
        ]

        for video in videos:
            try:
                feats = extract_features(video)
                x_list.append(feats)
                y_list.append(idx)
            except Exception:
                continue

    if not x_list:
        raise ValueError("No usable videos found after preprocessing.")

    return np.vstack(x_list), np.array(y_list, dtype=np.int64), idx_to_label


def train(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Collecting features from dataset...")
    x, y, idx_to_label = collect_dataset(dataset_dir)

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=args.val_split, random_state=42, stratify=y
    )

    train_ds = FeatureDataset(x_train, y_train)
    val_ds = FeatureDataset(x_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLPClassifier(input_dim=x.shape[1], num_classes=len(idx_to_label)).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                pred = logits.argmax(dim=1)
                correct += (pred == yb).sum().item()
                total += yb.size(0)

        val_acc = correct / max(total, 1)
        avg_train_loss = train_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch}/{args.epochs} | train_loss={avg_train_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = model.state_dict()

    if best_state is None:
        best_state = model.state_dict()

    payload = {
        "state_dict": best_state,
        "idx_to_label": idx_to_label,
        "input_dim": int(x.shape[1]),
    }
    torch.save(payload, out_path)

    labels_path = out_path.with_suffix(".labels.json")
    labels_path.write_text(json.dumps(idx_to_label, indent=2), encoding="utf-8")

    print(f"Saved checkpoint: {out_path}")
    print(f"Saved labels json: {labels_path}")
    print(f"Best validation accuracy: {best_acc:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train lip reading classifier on extracted lip motion features.")
    parser.add_argument("--dataset-dir", required=True, help="Path with label subfolders containing videos.")
    parser.add_argument("--out", default="models/lip_reader.pt", help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())