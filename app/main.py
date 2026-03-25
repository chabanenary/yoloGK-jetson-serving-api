"""
GalleryKeeper Serving API
Real-time image classification via REST API using YOLO11 on NVIDIA Jetson Nano.
"""

import os
import io
import logging
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from app.model import GalleryKeeperModel

# Logging
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger(__name__)

# Model path — configurable via env variable
MODEL_PATH = os.getenv("MODEL_PATH", "models/gallerykeeper.onnx")

app = FastAPI(
    title="GalleryKeeper Serving API",
    description="Image classification API — detects sensitive content "
                "using a custom-trained YOLO11 model on NVIDIA Jetson Nano (GPU/CUDA).",
    version="1.0.0",
)

# Mount static files
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Load model once at startup
model = GalleryKeeperModel(MODEL_PATH)


@app.get("/", include_in_schema=False)
def ui():
    """Serve the web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check():
    """Liveness probe — used by Docker healthcheck and Kubernetes."""
    return {
        "status": "healthy",
        "model_loaded": model.is_loaded(),
        "model_path": MODEL_PATH,
    }


@app.get("/device")
def device_info():
    """Returns GPU/CUDA availability and active inference provider."""
    import onnxruntime as ort

    providers = ort.get_available_providers()
    active = model.session.get_providers() if model.is_loaded() else []
    gpu_active = "CUDAExecutionProvider" in active or "TensorrtExecutionProvider" in active

    return {
        "gpu_available": gpu_active,
        "available_providers": providers,
        "active_providers": active,
    }


@app.post("/detect")
async def detect_objects(
    file: UploadFile = File(...),
    confidence: float = Query(0.5, ge=0.0, le=1.0, description="Confidence threshold"),
):
    """
    Detect sensitive content in an image.

    - **file**: image file (JPEG, PNG)
    - **confidence**: minimum confidence threshold (0.0 - 1.0)
    """
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    detections = model.predict(image, conf_threshold=confidence)

    return JSONResponse(content={
        "filename": file.filename,
        "detections": detections,
        "count": len(detections)
    })


@app.post("/detect/batch")
async def detect_batch(
    files: list[UploadFile] = File(...)
):
    """Inference on multiple images in a single request."""
    results = []
    for file in files:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        detections = model.predict(image)
        results.append({
            "filename": file.filename,
            "detections": detections,
            "count": len(detections)
        })
    return JSONResponse(content={"results": results})


@app.post("/classify")
async def classify_image(
    file: UploadFile = File(...),
    confidence: float = Query(0.5, ge=0.0, le=1.0, description="Confidence threshold"),
):
    """
    Classify a single image as safe or sensitive (legacy endpoint).

    - **file**: image file (JPEG, PNG)
    - **confidence**: minimum confidence threshold (0.0 - 1.0)
    """
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    detections = model.predict(image, conf_threshold=confidence)

    if not detections:
        return {
            "filename": file.filename,
            "classification": "safe",
            "confidence": 1.0,
            "detections": [],
        }

    top_detection = max(detections, key=lambda d: d["confidence"])
    category = top_detection["class"]

    return {
        "filename": file.filename,
        "classification": category,
        "confidence": top_detection["confidence"],
        "detections": [
            {
                "class": d["class"],
                "confidence": d["confidence"],
                "bbox": d["bbox"],
            } for d in detections
        ]
    }


@app.post("/classify/batch")
async def classify_batch(
    files: list[UploadFile] = File(...),
    confidence: float = Query(0.5, ge=0.0, le=1.0),
):
    """
    Classify multiple images in a single request.
    Returns per-image results and a summary.
    """
    results = []

    for file in files:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        detections = model.predict(image, conf_threshold=confidence)

        if not detections:
            results.append({
                "filename": file.filename,
                "classification": "safe",
                "confidence": 1.0,
            })
        else:
            top = max(detections, key=lambda d: d["confidence"])
            results.append({
                "filename": file.filename,
                "classification": top["class"],
                "confidence": top["confidence"],
            })

    summary = {
        "total": len(results),
        "safe": sum(1 for r in results if r["classification"] == "safe"),
        "sensitive": sum(1 for r in results if r["classification"] == "sensitive"),
    }

    return {"results": results, "summary": summary}
