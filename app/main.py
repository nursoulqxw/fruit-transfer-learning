"""Website for the fruit project: try the model, browse every result, keep a prediction history.

Run locally:  uvicorn app.main:app --reload      (then open http://localhost:8000)
API docs:     http://localhost:8000/docs
"""
import io
import os
import re
import sys
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predictor import CLASSES, GATE_THRESHOLD, Predictor  # noqa: E402

from app import results  # noqa: E402
from app.storage import Storage  # noqa: E402

RUN = os.getenv("MODEL_RUN", "conf_sgd_strong_seed2")  # final model, median seed
CHECKPOINT = os.getenv("CHECKPOINT", str(ROOT / "checkpoints" / f"{RUN}.pt"))
DEFAULT_THRESHOLD = float(os.getenv("THRESHOLD", "0.8"))
GATE = float(os.getenv("GATE_THRESHOLD", str(GATE_THRESHOLD)))  # "is it a fruit at all?" (src/calibrate_gate.py)
STORAGE_DIR = os.getenv("STORAGE_DIR", str(ROOT / "storage"))
MAX_BYTES = 10 * 1024 * 1024  # reject uploads over 10 MB
FIGURES = {"confusion_matrix.png", "curves.png", "top20_errors.jpg"}
PHOTO_NAME = re.compile(r"^IMG_\d{4}\.jpg$")

state = {}


@asynccontextmanager
async def lifespan(app):
    state["predictor"] = Predictor(CHECKPOINT)  # load the weights once, not on every request
    state["storage"] = Storage(STORAGE_DIR)
    yield
    state.clear()


app = FastAPI(title="Fruit classifier", version="2.0", lifespan=lifespan)


# ---------- model ----------

@app.get("/health")
def health():
    return {"status": "ok", "model": RUN, "classes": CLASSES, "default_threshold": DEFAULT_THRESHOLD, "gate_threshold": GATE}


@app.post("/predict")
async def predict(file: UploadFile = File(...),
                  threshold: float = Query(DEFAULT_THRESHOLD, ge=0.0, le=1.0),
                  upright: bool = Query(True, description="rotate the photo by its EXIF tag first"),
                  gate: bool = Query(True, description="first check that the photo shows a fruit at all"),
                  save: bool = Query(False, description="store the photo in the history (user consent)"),
                  source: str = Query("upload", pattern="^(upload|example)$")):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "file is larger than 10 MB")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "not an image (JPEG or PNG expected; convert iPhone HEIC to JPEG first)")
    result = state["predictor"].predict(image, threshold=threshold, upright=upright, use_gate=gate, gate_threshold=GATE)
    pid = state["storage"].add(file.filename, RUN, result, image if save else None, source)
    return {"id": pid, "filename": file.filename, "model": RUN, **result}


# ---------- project results ----------

@app.get("/api/summary")
def summary():
    return {"groups": results.summary(), "final_run": RUN}


@app.get("/api/runs")
def runs():
    return results.runs()


@app.get("/api/run/{run}")
def run(run: str):
    try:
        return results.run_detail(run)
    except KeyError:
        raise HTTPException(404, "unknown run")


@app.get("/api/experiments")
def experiments():
    return results.experiments()


@app.get("/api/experiments.md", response_class=PlainTextResponse)
def experiments_md():
    return results.experiments_markdown()


@app.get("/api/errors")
def errors():
    return results.errors()


@app.get("/api/threshold")
def threshold():
    return results.threshold()


@app.get("/figures/{name}")
def figure(name: str):
    if name not in FIGURES:
        raise HTTPException(404)
    return FileResponse(ROOT / "results" / "analysis" / name)


@lru_cache(maxsize=1024)
def thumbnail(path, size):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((size, size))
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=80)
    return buf.getvalue()


@app.get("/img/{split}/{cls}/{name}")
def photo(split: str, cls: str, name: str, size: int = Query(256, ge=0, le=1024)):
    # only photos from data/test and data/dev, checked by pattern: no path traversal
    if split not in ("test", "dev") or cls not in CLASSES or not PHOTO_NAME.match(name):
        raise HTTPException(404)
    path = ROOT / "data" / split / cls / name
    if not path.exists():
        raise HTTPException(404)
    if size == 0:  # the original file, e.g. to send it to /predict
        return FileResponse(path, media_type="image/jpeg")
    return Response(thumbnail(str(path), size), media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"})


# ---------- history (storage) ----------

@app.get("/api/history")
def history(limit: int = Query(200, ge=1, le=1000)):
    store = state["storage"]
    return {"stats": store.stats(), "items": store.list(limit)}


@app.get("/history/{pid}.jpg")
def history_photo(pid: int):
    path = state["storage"].photo_path(pid)
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg")


@app.delete("/api/history/{pid}")
def history_delete(pid: int):
    if not state["storage"].delete(pid):
        raise HTTPException(404)
    return {"deleted": pid}


# ---------- frontend ----------

@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")
