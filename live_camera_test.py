"""CLI tool for real-time UNO card detection using a webcam feed."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from uno_detector.config import DEFAULT_MODEL_PATH
from uno_detector.detector import UnoCardDetector
from uno_detector.game_logic import calculate_hand_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real-time UNO card detection on a webcam stream."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to YOLOv8 weights (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum confidence threshold (default: 0.25).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detector = UnoCardDetector(model_path=args.model)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: Could not open camera index {args.camera}.")
        return 1

    prev_time = time.perf_counter()
    print("Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from camera.")
                break

            annotated, detections, _ = detector.predict(frame, conf=args.conf)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            score = calculate_hand_score(d.label for d in detections)
            hud = f"FPS: {fps:.1f} | Cards: {len(detections)} | Score: {score} pts"
            cv2.putText(
                annotated,
                hud,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            cv2.imshow("UNO Card Detection - Live", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
