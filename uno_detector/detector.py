"""Reusable YOLOv8 inference wrapper for UNO card detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from .config import DEFAULT_MODEL_PATH, IMAGE_MODIFICATIONS, NAME_MAPPING
from .game_logic import get_card_points, parse_card_label


@dataclass(frozen=True)
class Detection:
    """Structured representation of a single detected UNO card."""

    raw_label: str
    label: str
    confidence: float
    bbox: list[int]  # [x1, y1, x2, y2]
    color: str | None
    value: str
    points: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize detection to a JSON-friendly dictionary."""
        return asdict(self)


def apply_image_modification(image: np.ndarray, modification: str) -> np.ndarray:
    """Apply a preprocessing transform to improve detection under tough lighting."""
    img = image.copy()
    if modification == "contrast":
        return cv2.convertScaleAbs(img, alpha=1.5, beta=0)
    if modification == "brightness":
        return cv2.convertScaleAbs(img, alpha=1.0, beta=30)
    if modification == "sharpen":
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        return cv2.filter2D(img, -1, kernel)
    if modification == "blur":
        return cv2.GaussianBlur(img, (3, 3), 0)
    if modification == "equalize":
        img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    return img


class UnoCardDetector:
    """Wrapper around a trained Ultralytics YOLOv8 model for UNO cards."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        name_mapping: dict[str, str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model weights not found at '{self.model_path}'. "
                "Ensure best.pt exists or pass a valid --model path."
            )
        self.model = YOLO(str(self.model_path))
        self.name_mapping = name_mapping or NAME_MAPPING

    def _extract_detections(self, results: Any) -> list[Detection]:
        detections: list[Detection] = []
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy()

            for box, conf, class_id in zip(boxes, confidences, class_ids):
                x1, y1, x2, y2 = (int(v) for v in box)
                raw_label = self.model.names[int(class_id)]
                label = self.name_mapping.get(raw_label, raw_label)
                color, value = parse_card_label(label)
                detections.append(
                    Detection(
                        raw_label=raw_label,
                        label=label,
                        confidence=round(float(conf), 4),
                        bbox=[x1, y1, x2, y2],
                        color=color,
                        value=value,
                        points=get_card_points(label),
                    )
                )
        return detections

    @staticmethod
    def draw_detections(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Return a copy of ``image_bgr`` annotated with bounding boxes and labels."""
        annotated = image_bgr.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            text = f"{det.label}: {det.confidence:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                text,
                (x1, max(y1 - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )
        return annotated

    def predict(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        use_enhancement: bool = False,
        target_size: tuple[int, int] | None = None,
        early_stop_conf: float = 0.8,
    ) -> tuple[np.ndarray, list[Detection], str]:
        """Run UNO card detection on a BGR OpenCV image.

        Returns:
            A tuple ``(annotated_bgr, detections, modification_used)``.
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        working = (
            cv2.resize(image_bgr, target_size, interpolation=cv2.INTER_LINEAR)
            if target_size is not None
            else image_bgr
        )

        if not use_enhancement:
            results = self.model(working, conf=conf, verbose=False)
            detections = self._extract_detections(results)
            return self.draw_detections(working, detections), detections, "original"

        best_detections: list[Detection] = []
        best_image = working
        best_mod = "original"
        best_mean_conf = -1.0

        for modification in IMAGE_MODIFICATIONS:
            modified = apply_image_modification(working, modification)
            results = self.model(modified, conf=conf, verbose=False)
            detections = self._extract_detections(results)
            if detections:
                mean_conf = sum(d.confidence for d in detections) / len(detections)
                if mean_conf > best_mean_conf:
                    best_mean_conf = mean_conf
                    best_detections = detections
                    best_image = modified
                    best_mod = modification
                    if mean_conf >= early_stop_conf:
                        break

        return self.draw_detections(best_image, best_detections), best_detections, best_mod
