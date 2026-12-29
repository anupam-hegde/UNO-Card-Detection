"""Visualize class distribution for a YOLO-format UNO card dataset."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

from uno_detector.config import NAME_MAPPING


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze class distribution in a YOLO-format UNO dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("UNO-DATASET--3/train"),
        help="Path to dataset split containing images/ and labels/.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional path to save the histogram PNG instead of showing it.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    images_dir = args.dataset_dir / "images"
    labels_dir = args.dataset_dir / "labels"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        print(f"Error: Expected images/ and labels/ inside '{args.dataset_dir}'.")
        return 1

    images = list(images_dir.iterdir())
    label_files = list(labels_dir.glob("*.txt"))
    print(f"Number of images: {len(images)}")
    print(f"Number of label files: {len(label_files)}")

    class_counts: Counter[int] = Counter()
    for label_file in label_files:
        with label_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if parts:
                    class_counts[int(parts[0])] += 1

    id_to_name = {i: name for i, name in enumerate(NAME_MAPPING.values())}
    sorted_items = sorted(class_counts.items())
    names = [id_to_name.get(cid, f"class-{cid}") for cid, _ in sorted_items]
    counts = [count for _, count in sorted_items]

    plt.style.use("ggplot")
    plt.figure(figsize=(15, 6))
    plt.bar(names, counts)
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("Class Name")
    plt.ylabel("Frequency")
    plt.title(f"UNO Card Class Distribution ({args.dataset_dir})")
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=150)
        print(f"Saved histogram to '{args.save}'.")
    else:
        plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
