"""FastAPI web app and JSON REST API for UNO card detection."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.templating import Jinja2Templates
from PIL import Image

from uno_detector.config import DEFAULT_MODEL_PATH
from uno_detector.detector import UnoCardDetector
from uno_detector.game_logic import calculate_hand_score, find_playable_cards

app = FastAPI(
    title="UNO Card Detection API",
    description="Real-time UNO card detection, hand scoring, and legal move assistant powered by YOLOv8.",
    version="1.0.0",
)

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

_detector: UnoCardDetector | None = None


def get_detector() -> UnoCardDetector:
    """Lazily initialize the YOLO detector on first request."""
    global _detector
    if _detector is None:
        _detector = UnoCardDetector(model_path=DEFAULT_MODEL_PATH)
    return _detector


async def _decode_uploaded_image(file: UploadFile) -> np.ndarray:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def _encode_jpeg_bytes(image_bgr: np.ndarray) -> bytes:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_io = io.BytesIO()
    Image.fromarray(image_rgb).save(img_io, format="JPEG")
    img_io.seek(0)
    return img_io.getvalue()


def generate_frames():
    """Stream annotated frames from the default local webcam."""
    detector = get_detector()
    cap = cv2.VideoCapture(0)
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated, _, _ = detector.predict(frame)
            ok, buffer = cv2.imencode(".jpg", annotated)
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        cap.release()


@app.get("/health")
def health_check() -> dict[str, str]:
    """Lightweight health check endpoint."""
    return {"status": "ok", "model_path": str(DEFAULT_MODEL_PATH)}


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    """Render main upload page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/video", response_class=HTMLResponse)
def start_video(request: Request):
    """Render live video detection page."""
    return templates.TemplateResponse("video.html", {"request": request})


@app.get("/video_feed")
def video_feed():
    """MJPEG webcam streaming endpoint."""
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/process_frame")
async def process_frame(image: UploadFile = File(...)):
    """Process a single frame sent from the browser webcam."""
    img_bgr = await _decode_uploaded_image(image)
    annotated, _, _ = get_detector().predict(img_bgr)
    return Response(content=_encode_jpeg_bytes(annotated), media_type="image/jpeg")


@app.post("/upload")
async def upload_image(image: UploadFile = File(...)):
    """Handle image upload and return the annotated JPEG image."""
    if not image.filename:
        raise HTTPException(status_code=400, detail="No image selected.")
    img_bgr = await _decode_uploaded_image(image)
    annotated, _, _ = get_detector().predict(img_bgr)
    return Response(content=_encode_jpeg_bytes(annotated), media_type="image/jpeg")


@app.post("/detect")
async def detect_json(
    image: UploadFile = File(...),
    conf: float = Form(0.25, ge=0.0, le=1.0),
    top_card: Optional[str] = Form(None),
    enhance: bool = Form(False),
):
    """JSON API returning structured detections, hand score, and playable cards."""
    if not image.filename:
        raise HTTPException(status_code=400, detail="No image selected.")

    img_bgr = await _decode_uploaded_image(image)
    _, detections, mod_used = get_detector().predict(
        img_bgr, conf=conf, use_enhancement=enhance
    )

    labels = [d.label for d in detections]
    payload: dict[str, object] = {
        "count": len(detections),
        "hand_score": calculate_hand_score(labels),
        "preprocessing": mod_used,
        "detections": [d.to_dict() for d in detections],
    }
    if top_card:
        payload["top_card"] = top_card
        payload["playable_cards"] = find_playable_cards(labels, top_card)

    return payload


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    reload = os.getenv("RELOAD", "false").lower() in ("1", "true", "yes")
    uvicorn.run("fastapi_app:app", host=host, port=port, reload=reload)
