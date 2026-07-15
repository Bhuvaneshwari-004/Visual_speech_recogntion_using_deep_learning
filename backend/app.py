from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .inference import InferenceEngine


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
TEMP_DIR = BASE_DIR / "temp"
MODEL_DIR = BASE_DIR / "models"

for directory in (UPLOAD_DIR, TEMP_DIR, MODEL_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Lip Reading System")
app.mount("/static", StaticFiles(directory=BASE_DIR / "backend" / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "backend" / "templates"))
engine = InferenceEngine(model_dir=MODEL_DIR)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".mkv", ".mpg", ".mpeg"}


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)) -> dict:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file format.")

    target = UPLOAD_DIR / f"upload{ext}"
    with target.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        pred = engine.infer_video(target)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "text": pred.text,
        "confidence": round(pred.confidence, 3),
        "model": pred.model_name,
        "mode": "upload",
    }


@app.post("/predict/live")
async def predict_live(file: UploadFile = File(...)) -> dict:
    ext = Path(file.filename or "live.webm").suffix.lower() or ".webm"
    if ext not in ALLOWED_EXTENSIONS:
        ext = ".webm"

    temp_file = TEMP_DIR / f"live_clip{ext}"
    with temp_file.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        pred = engine.infer_video(temp_file)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "text": pred.text,
        "confidence": round(pred.confidence, 3),
        "model": pred.model_name,
        "mode": "live",
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}