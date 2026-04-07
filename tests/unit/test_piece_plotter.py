"""Unit tests for piece detection visualization helpers."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import PieceDetector
from mandorlo.types_ import Placement, SolvedPuzzle
from mandorlo.visualization import (
    PiecePlotter,
    SolutionVideoRenderer,
    VideoRenderConfig,
)


def test_render_detection_returns_rgb_image(image_2x3_bgr: NDArray[np.uint8]) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(image_2x3_bgr)

    overlay = PiecePlotter().render_detection(image_2x3_bgr, result)

    assert overlay.dtype == np.uint8
    assert overlay.shape == image_2x3_bgr.shape


def test_render_detection_accepts_grayscale_input(
    image_generated_square_gray: NDArray[np.uint8],
) -> None:
    detector = PieceDetector(min_area=100)
    result = detector.detect(image_generated_square_gray)

    overlay = PiecePlotter().render_detection(image_generated_square_gray, result)

    assert overlay.dtype == np.uint8
    assert overlay.ndim == 3
    assert overlay.shape[2] == 3


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_render_detection_rejects_invalid_alpha(
    image_2x3_bgr: NDArray[np.uint8], alpha: float
) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(image_2x3_bgr)

    with pytest.raises(ValueError):
        PiecePlotter().render_detection(image_2x3_bgr, result, fill_alpha=alpha)


def test_render_solution_canvas_with_manual_2x3_replot_solution(
    image_2x3_replot_norot_bgr: NDArray[np.uint8],
) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(cv2.bitwise_not(image_2x3_replot_norot_bgr))

    assert len(result.pieces) == 6

    pieces_by_id = {piece.id: piece for piece in result.pieces}
    manual_solution_ids = [0, 1, 2, 3, 4, 5]
    # placement.x/y are interpreted as absolute piece-center coordinates.
    x_centers = [120.0, 280.0, 440.0]
    y_centers = [120.0, 280.0]
    placements = {
        pid: Placement(
            piece_id=pid,
            x=x_centers[idx % 3],
            y=y_centers[idx // 3],
            rotation_deg=0,
        )
        for idx, pid in enumerate(manual_solution_ids)
    }
    solved = SolvedPuzzle(pieces=pieces_by_id, placements=placements)

    canvas = PiecePlotter().render_solution_canvas(
        image_2x3_replot_norot_bgr,
        solved,
        rows=2,
        cols=3,
        draw_piece_ids=True,
    )
    canvas_no_color = PiecePlotter().render_solution_canvas(
        image_2x3_replot_norot_bgr,
        solved,
        rows=2,
        cols=3,
        draw_piece_ids=True,
        colorize_pieces=False,
    )

    assert canvas.dtype == np.uint8
    assert canvas.ndim == 3
    assert canvas.shape[2] == 3
    assert canvas.shape[:2] == image_2x3_replot_norot_bgr.shape[:2]
    # Ensure we drew content (not just white background).
    assert np.any(canvas < 250)
    # Colorized rendering should differ from non-colorized rendering.
    assert not np.array_equal(canvas, canvas_no_color)


def test_solution_video_renderer_moves_pieces_in_order(
    image_2x3_replot_norot_bgr: NDArray[np.uint8],
) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(cv2.bitwise_not(image_2x3_replot_norot_bgr))

    pieces_by_id = {piece.id: piece for piece in result.pieces}
    starts = {
        piece.id: (
            piece.bounding_box[0] + (piece.bounding_box[2] / 2.0),
            piece.bounding_box[1] + (piece.bounding_box[3] / 2.0),
        )
        for piece in result.pieces
    }

    solved = SolvedPuzzle(
        pieces=pieces_by_id,
        placements={
            0: Placement(piece_id=0, x=120.0, y=120.0, rotation_deg=0),
            1: Placement(piece_id=1, x=280.0, y=120.0, rotation_deg=0),
            2: Placement(piece_id=2, x=440.0, y=120.0, rotation_deg=0),
            3: Placement(piece_id=3, x=120.0, y=280.0, rotation_deg=0),
            4: Placement(piece_id=4, x=280.0, y=280.0, rotation_deg=0),
            5: Placement(piece_id=5, x=440.0, y=280.0, rotation_deg=0),
        },
    )

    renderer = SolutionVideoRenderer()
    midway = renderer.build_animation_placements(
        solved,
        progress=0.5,
        order=[0, 1, 2, 3, 4, 5],
        start_positions=starts,
    )

    # At halfway with 6 sequential segments: first three done, last three not started.
    assert midway[0].x == pytest.approx(solved.placements[0].x)
    assert midway[1].x == pytest.approx(solved.placements[1].x)
    assert midway[2].x == pytest.approx(solved.placements[2].x)
    assert midway[5].x == pytest.approx(starts[5][0])
    assert midway[5].y == pytest.approx(starts[5][1])


def test_solution_video_renderer_calls_ffmpeg_and_writes_output(
    image_2x3_replot_norot_bgr: NDArray[np.uint8],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector = PieceDetector(min_area=500)
    result = detector.detect(cv2.bitwise_not(image_2x3_replot_norot_bgr))

    pieces_by_id = {piece.id: piece for piece in result.pieces}
    solved = SolvedPuzzle(
        pieces=pieces_by_id,
        placements={
            piece_id: Placement(
                piece_id=piece_id,
                x=120.0 + (idx % 3) * 160.0,
                y=120.0 + (idx // 3) * 160.0,
                rotation_deg=0,
            )
            for idx, piece_id in enumerate(sorted(pieces_by_id.keys()))
        },
    )

    captured: dict[str, object] = {}
    output_path = tmp_path / "solution.mp4"

    def fake_run(
        cmd: list[str], check: bool, capture_output: bool, text: bool
    ) -> object:
        captured["cmd"] = cmd
        captured["check"] = check
        captured["capture_output"] = capture_output
        captured["text"] = text
        output_path.write_bytes(b"fake-mp4")

        class Completed:
            returncode = 0
            stdout = ""
            stderr = ""

        return Completed()

    monkeypatch.setattr(
        "mandorlo.visualization.piece_plotter.shutil.which", lambda _: "ffmpeg"
    )
    monkeypatch.setattr("mandorlo.visualization.piece_plotter.subprocess.run", fake_run)

    renderer = SolutionVideoRenderer()
    out = renderer.render_solution_video(
        image_2x3_replot_norot_bgr,
        solved,
        output_path,
        rows=2,
        cols=3,
        config=VideoRenderConfig(fps=4, duration_seconds=0.5, hold_end_seconds=0.0),
    )

    assert out == output_path
    assert output_path.exists()
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[0] == "ffmpeg"
    assert "-framerate" in cmd
    assert "-vf" in cmd
    assert "pad=ceil(iw/2)*2:ceil(ih/2)*2" in cmd
    assert str(output_path) in cmd
