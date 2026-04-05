"""Unit tests for synthetic square piece generation."""

import numpy as np
import pytest

from mandorlo.data.generative_piece import GenerativePiece, GenerativePieceConfig


def test_generate_square_defaults_to_black_outline_on_white_background() -> None:
    image = GenerativePiece.generate_square(GenerativePieceConfig())

    assert image.dtype == np.uint8
    assert image.shape == (256, 256)
    assert int(image[0, 0]) == 255
    assert int(image.min()) == 0


def test_generate_square_supports_non_black_square() -> None:
    config = GenerativePieceConfig(square_black=False, background_white=False)
    image = GenerativePiece.generate_square(config)

    assert int(image[0, 0]) == 0
    assert int(image.max()) == 255


def test_generate_square_line_width_affects_black_pixel_count() -> None:
    thin = GenerativePiece.generate_square(GenerativePieceConfig(line_width=1))
    thick = GenerativePiece.generate_square(GenerativePieceConfig(line_width=9))

    thin_black = int(np.count_nonzero(thin == 0))
    thick_black = int(np.count_nonzero(thick == 0))
    assert thick_black > thin_black
