"""CLI entry point for mandorlo."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from mandorlo.data import PieceReplotConfig, PieceReplotGenerator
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
    parser.add_argument(
        "--generate-replot",
        action="store_true",
        help="Generate a randomized non-overlapping replot image from detected pieces",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path for generated replot image (required with --generate-replot)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed used for replot generation",
    )
    parser.add_argument(
        "--max-rotation-deg",
        type=float,
        default=15.0,
        help="Maximum absolute random rotation in degrees (default: 15.0)",
    )
    parser.add_argument(
        "--max-translate-px",
        type=int,
        default=40,
        help="Maximum absolute random translation in pixels (default: 40)",
    )
    parser.add_argument(
        "--canvas-scale",
        type=float,
        default=1.6,
        help="Output canvas scale relative to input image (default: 1.6)",
    )
    parser.add_argument(
        "--background-white",
        action="store_true",
        default=True,
        help="Use a white background for generated replot output (default: white)",
    )
    parser.add_argument(
        "--background-black",
        action="store_true",
        help="Use a black background for generated replot output",
    )
    parser.add_argument(
        "--overlap-tolerance",
        type=float,
        default=0.0,
        help="Maximum allowed intersection area as fraction of piece area (0.0=none, 1.0=complete; default: 0.0)",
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


def _save_image(image_path: Path, image: NDArray[np.uint8]) -> None:
    """Save an image to disk, creating parent directories when needed."""
    image_path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(image_path), image)
    if not success:
        raise ValueError(f"Could not write image: {image_path}")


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
    if args.max_translate_px < 0:
        print("error: --max-translate-px must be >= 0", file=sys.stderr)
        return 1
    if args.canvas_scale < 1.0:
        print("error: --canvas-scale must be >= 1.0", file=sys.stderr)
        return 1
    if args.overlap_tolerance < 0.0 or args.overlap_tolerance > 1.0:
        print("error: --overlap-tolerance must be in [0.0, 1.0]", file=sys.stderr)
        return 1
    if args.generate_replot and args.output is None:
        print("error: --output is required with --generate-replot", file=sys.stderr)
        return 1

    try:
        image = _load_image(args.image)

        if args.generate_replot:
            config = PieceReplotConfig(
                min_area=args.min_area,
                bright_threshold_low=args.bright_threshold_low,
                max_rotation_deg=args.max_rotation_deg,
                max_translate_px=args.max_translate_px,
                seed=args.seed,
                background_white=args.background_white and (not args.background_black),
                canvas_scale=args.canvas_scale,
                overlap_tolerance=args.overlap_tolerance,
            )
            replot = PieceReplotGenerator().generate(image, config)
            assert args.output is not None
            _save_image(args.output, replot.image)

            print(f"image={args.image}")
            print(f"output={args.output}")
            print(f"generated_pieces={len(replot.placed_bounding_boxes)}")
            return 0

        detector = PieceDetector(
            min_area=args.min_area,
            bright_threshold_low=args.bright_threshold_low,
        )
        result = detector.detect(image)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"image={args.image}")
    print(f"detected_pieces={len(result.bounding_boxes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
