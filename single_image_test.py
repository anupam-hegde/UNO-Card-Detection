"""CLI tool for running UNO card detection on a single image."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from uno_detector.config import DEFAULT_MODEL_PATH
from uno_detector.detector import UnoCardDetector
from uno_detector.game_logic import calculate_hand_score, find_playable_cards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect UNO cards in a single image using YOLOv8."
    )
    parser.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Path to the input image file.",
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
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("result_image.jpg"),
        help="Path to save the annotated output image.",
    )
    parser.add_argument(
        "--enhance",
        action="store_true",
        help="Try image enhancements (contrast, brightness, sharpen, equalize).",
    )
    parser.add_argument(
        "--top-card",
        type=str,
        default=None,
        help="Optional top discard card (e.g. 'red 5') to list legally playable cards.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open an OpenCV preview window.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.image.is_file():
        print(f"Error: Image file '{args.image}' does not exist.")
        return 1

    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Error: Could not read image '{args.image}'.")
        return 1

    detector = UnoCardDetector(model_path=args.model)
    annotated, detections, mod_used = detector.predict(
        image,
        conf=args.conf,
        use_enhancement=args.enhance,
    )

    cv2.imwrite(str(args.output), annotated)
    print(f"Saved annotated image to '{args.output}' (preprocessing: {mod_used})")

    if not detections:
        print("No UNO cards detected.")
    else:
        labels = [d.label for d in detections]
        total_score = calculate_hand_score(labels)
        print(f"Detected {len(detections)} card(s) | Hand Score: {total_score} pts")
        for idx, det in enumerate(detections, start=1):
            print(f"  {idx}. {det.label} ({det.confidence:.2%}, {det.points} pts)")

        if args.top_card:
            playable = find_playable_cards(labels, args.top_card)
            print(
                f"Playable on '{args.top_card}': "
                f"{', '.join(playable) if playable else 'None'}"
            )

    if not args.no_display:
        cv2.imshow("UNO Card Detection", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
