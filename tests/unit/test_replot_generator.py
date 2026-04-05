"""Unit tests for randomized piece replot generation."""

import numpy as np
from numpy.typing import NDArray

from mandorlo.data.replot_generator import PieceReplotConfig, PieceReplotGenerator
from mandorlo.detection.piece_detector import PieceDetector


def _boxes_overlap(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> bool:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    overlap_x = min(ax + aw, bx + bw) - max(ax, bx)
    overlap_y = min(ay + ah, by + bh) - max(ay, by)
    return overlap_x > 0 and overlap_y > 0


def test_replot_generator_produces_non_overlapping_boxes(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    generator = PieceReplotGenerator()
    config = PieceReplotConfig(
        seed=7,
        max_rotation_deg=10.0,
        max_translate_px=60,
        canvas_scale=1.6,
    )

    output = generator.generate(image_2x3_bgr, config)

    assert output.image.shape[0] >= image_2x3_bgr.shape[0]
    assert output.image.shape[1] >= image_2x3_bgr.shape[1]
    assert len(output.placed_bounding_boxes) == 6

    for i, box_a in enumerate(output.placed_bounding_boxes):
        for j, box_b in enumerate(output.placed_bounding_boxes):
            if i >= j:
                continue
            assert not _boxes_overlap(box_a, box_b)


def test_replot_generator_is_deterministic_with_seed(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    generator = PieceReplotGenerator()
    config = PieceReplotConfig(
        seed=42,
        max_rotation_deg=12.0,
        max_translate_px=50,
        canvas_scale=1.6,
    )

    out_a = generator.generate(image_2x3_bgr, config)
    out_b = generator.generate(image_2x3_bgr, config)

    assert out_a.placed_bounding_boxes == out_b.placed_bounding_boxes
    assert np.array_equal(out_a.image, out_b.image)


def test_replot_output_still_detects_same_piece_count(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    generator = PieceReplotGenerator()
    detector = PieceDetector(min_area=500)

    output = generator.generate(
        image_2x3_bgr,
        PieceReplotConfig(seed=1, canvas_scale=1.6),
    )
    result = detector.detect(output.image)

    assert len(result.pieces) == 6
