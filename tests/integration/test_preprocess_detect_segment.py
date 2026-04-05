"""Integration tests for preprocess -> detect -> segment pipeline."""

import numpy as np
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import PieceDetector
from mandorlo.image.preprocessing import denoise_gaussian, normalize_uint8, to_grayscale
from mandorlo.segmentation.piece_segmenter import PieceSegmenter


def test_pipeline_detects_and_segments_6_pieces(
    image_2x3_bgr: NDArray[np.uint8],
) -> None:
    gray = to_grayscale(image_2x3_bgr)
    norm = normalize_uint8(gray)
    preprocessed = denoise_gaussian(norm, ksize=3)

    detector = PieceDetector(min_area=500)
    detection = detector.detect(preprocessed)

    segmenter = PieceSegmenter(min_area=500)
    segmentation = segmenter.segment(image_2x3_bgr)

    assert len(detection.bounding_boxes) == 6
    assert len(segmentation.pieces) == 6
