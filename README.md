# Lip Reading System (Video Upload + Live Camera)

This project is a Python-based lip reading system with:

- Video upload inference (works even when there is no audio)
- Live camera mode from browser (records short clips and predicts continuously)
- FastAPI backend + modern web frontend

## Important Note

True lip reading quality requires a trained deep-learning model and a large dataset (for example GRID, LRW, LRS2, or LRS3). This repository gives you:

- A working full-stack app
- A robust preprocessing pipeline (mouth region extraction)
- A pluggable inference engine
- A trainable PyTorch model pipeline
- A fallback baseline classifier for demo/testing

Inference auto-load order is:

1. `models/lip_reader.pt` (PyTorch checkpoint)
2. `models/lip_reader.joblib` (scikit-learn)
3. fallback heuristic baseline

## 1) Setup

```bash
cd "/Users/bhuvaneshwari/Lip_reading "
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Run

```bash
uvicorn backend.app:app --reload
```

Open: `http://127.0.0.1:8000`

## 3) Features

- Upload a video (`.mp4`, `.mov`, `.webm`, `.avi`) for prediction
- Live mode:
  - Browser requests camera access
  - Records a short clip every few seconds
  - Sends clip to backend
  - Displays predicted word/phrase

## 4) Project Structure

```text
backend/
  app.py
  inference.py
  preprocessing.py
  model.py
  templates/
    index.html
  static/
    style.css
    script.js
models/
  .gitkeep
uploads/
  .gitkeep
temp/
  .gitkeep
requirements.txt
README.md
```

## 5) Train Your Own Model

If your data is GRID-style (for example speaker folders like `s1` and `.align` files), first convert it to label folders:

```bash
python training/prepare_grid_dataset.py --align-root ~/Downloads --out dataset
```

If alignments and videos are in different folders, pass both roots:

```bash
python training/prepare_grid_dataset.py --align-root ~/Downloads/align --video-root ~/Downloads/s1 --out dataset
```

This will create:

```text
dataset/
  hello/
  please/
  bin/
  ...
```

Then train the model with `training/train.py`.

Prepare dataset folders like this:

```text
dataset/
  hello/
    clip1.mp4
    clip2.mp4
  thanks/
    clip3.mp4
  yes/
    clip4.mp4
```

Then train:

```bash
python training/train.py --dataset-dir dataset --out models/lip_reader.pt --epochs 30
```

After training, restart the server and it will automatically use the new model.

## 6) Upgrade Path

1. Replace feature-based MLP with sequence model (3D CNN + BiLSTM or Transformer + CTC).
2. Train on larger datasets like LRW/LRS2/LRS3.
3. Keep API and frontend unchanged for smooth upgrades.

This keeps your product interface stable while you improve model quality.
