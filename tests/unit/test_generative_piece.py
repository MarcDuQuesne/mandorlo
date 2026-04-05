"""Unit tests for synthetic piece generation."""

import numpy as np
import pytest

from mandorlo.data.generative_piece import (
    BaseImageConfig,
    CircleSpec,
    GenerativePiece,
    GenerativePieceConfig,
    SquareSpec,
)


def test_create_base_image_defaults_to_white_canvas() -> None:
    image = GenerativePiece.create_base_image(BaseImageConfig())

    assert image.dtype == np.uint8
    assert image.shape == (256, 256)
    assert int(image.min()) == 255
    assert int(image.max()) == 255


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


def test_draw_squares_supports_multiple_squares() -> None:
    image = GenerativePiece.generate_scene(
        base_config=BaseImageConfig(image_size=200, background_white=True),
        squares=[
            SquareSpec(top_left=(20, 20), size=40, line_width=2, black=True),
            SquareSpec(top_left=(120, 120), size=50, line_width=3, black=True),
        ],
    )

    assert image.shape == (200, 200)
    assert int(image.min()) == 0
    assert int(image[0, 0]) == 255


def test_draw_circle_on_base_image() -> None:
    base = GenerativePiece.create_base_image(
        BaseImageConfig(image_size=200, background_white=True)
    )
    image = GenerativePiece.draw_circle(
        base,
        CircleSpec(center=(100, 100), radius=40, line_width=4, black=True),
    )

    assert image.shape == (200, 200)
    assert int(image.min()) == 0
    assert int(image[100, 100]) == 255


def test_draw_filled_square_colors_interior() -> None:
    base = GenerativePiece.create_base_image(
        BaseImageConfig(image_size=120, background_white=True)
    )
    image = GenerativePiece.draw_square(
        base,
        SquareSpec(top_left=(20, 20), size=60, black=True, filled=True),
    )

    assert int(image[50, 50]) == 0


def test_draw_filled_circle_colors_interior() -> None:
    base = GenerativePiece.create_base_image(
        BaseImageConfig(image_size=140, background_white=True)
    )
    image = GenerativePiece.draw_circle(
        base,
        CircleSpec(center=(70, 70), radius=25, black=True, filled=True),
    )

    assert int(image[70, 70]) == 0


def test_filled_shapes_cover_more_foreground_than_outline() -> None:
    base = GenerativePiece.create_base_image(
        BaseImageConfig(image_size=160, background_white=True)
    )

    square_outline = GenerativePiece.draw_square(
        base,
        SquareSpec(top_left=(30, 30), size=80, line_width=2, black=True, filled=False),
    )
    square_filled = GenerativePiece.draw_square(
        base,
        SquareSpec(top_left=(30, 30), size=80, line_width=2, black=True, filled=True),
    )
    circle_outline = GenerativePiece.draw_circle(
        base,
        CircleSpec(center=(80, 80), radius=30, line_width=2, black=True, filled=False),
    )
    circle_filled = GenerativePiece.draw_circle(
        base,
        CircleSpec(center=(80, 80), radius=30, line_width=2, black=True, filled=True),
    )

    assert int(np.count_nonzero(square_filled == 0)) > int(
        np.count_nonzero(square_outline == 0)
    )
    assert int(np.count_nonzero(circle_filled == 0)) > int(
        np.count_nonzero(circle_outline == 0)
    )


def test_generate_scene_can_mix_squares_and_circles() -> None:
    image = GenerativePiece.generate_scene(
        base_config=BaseImageConfig(image_size=220, background_white=False),
        squares=[SquareSpec(top_left=(40, 40), size=60, line_width=2, black=False)],
        circles=[CircleSpec(center=(150, 150), radius=25, line_width=3, black=False)],
    )

    assert image.shape == (220, 220)
    assert int(image[0, 0]) == 0
    assert int(image.max()) == 255


@pytest.mark.parametrize(
    "base_config, square_spec, circle_spec",
    [
        (BaseImageConfig(image_size=0), None, None),
        (BaseImageConfig(), SquareSpec(top_left=(-1, 10), size=20), None),
        (BaseImageConfig(), SquareSpec(top_left=(250, 250), size=20), None),
        (BaseImageConfig(), None, CircleSpec(center=(10, 10), radius=20)),
        (BaseImageConfig(), None, CircleSpec(center=(10, 10), radius=0)),
    ],
)
def test_generate_scene_rejects_invalid_specs(
    base_config: BaseImageConfig,
    square_spec: SquareSpec | None,
    circle_spec: CircleSpec | None,
) -> None:
    squares = [square_spec] if square_spec is not None else None
    circles = [circle_spec] if circle_spec is not None else None

    with pytest.raises(ValueError):
        GenerativePiece.generate_scene(
            base_config=base_config,
            squares=squares,
            circles=circles,
        )
