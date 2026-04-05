"""CLI entry point for mandorlo."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import PieceDetector


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="mandorlo",
        description="Detect puzzle pieces in an image.",
    )
    parser.add_argument("image", type=Path, help="Path to the puzzle image")
    parser.add_argument(
        "--min-area",
        type=int,
        default=500,
        help="Minimum connected-component area kept as a piece (default: 500)",
    )
    parser.add_argument(
        "--bright-threshold-low",
        type=int,
        default=170,
        help="Lower grayscale threshold for bright-piece detection (default: 170)",
    )
    return parser


def _load_image(image_path: Path) -> NDArray[np.uint8]:
    """Load a BGR image from disk and validate its existence."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Image is not readable: {image_path}")

    return image


def main(argv: Sequence[str] | None = None) -> int:
    """Main CLI entry point.

    Returns:
        int: Exit code (0 for success, 1 for error)
    """
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.min_area <= 0:
        print("error: --min-area must be > 0", file=sys.stderr)
        return 1
    if args.bright_threshold_low < 0 or args.bright_threshold_low > 255:
        print("error: --bright-threshold-low must be in [0, 255]", file=sys.stderr)
        return 1

    try:
        image = _load_image(args.image)
        detector = PieceDetector(
            min_area=args.min_area,
            bright_threshold_low=args.bright_threshold_low,
        )
        result = detector.detect(image)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"image={args.image}")
    print(f"detected_pieces={len(result.bounding_boxes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
