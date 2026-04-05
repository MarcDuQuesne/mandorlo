"""Unit tests for mandorlo CLI piece-count and generation commands."""

from pathlib import Path

import cv2
import pytest

from mandorlo import cli


def test_cli_detects_6_pieces_for_2x3_fixture(
    capsys: pytest.CaptureFixture[str], image_2x3_path: Path
) -> None:
    exit_code = cli.main([str(image_2x3_path), "--min-area", "500"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "detected_pieces=6" in captured.out


def test_cli_generates_replot_image(
    capsys: pytest.CaptureFixture[str],
    image_2x3_path: Path,
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "replot.png"

    exit_code = cli.main(
        [
            str(image_2x3_path),
            "--generate-replot",
            "--output",
            str(output_path),
            "--seed",
            "7",
            "--min-area",
            "500",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "generated_pieces=6" in captured.out
    assert output_path.exists()
    generated = cv2.imread(str(output_path), cv2.IMREAD_COLOR)
    assert generated is not None


def test_cli_generate_replot_requires_output(
    capsys: pytest.CaptureFixture[str], image_2x3_path: Path
) -> None:
    exit_code = cli.main([str(image_2x3_path), "--generate-replot"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "--output is required" in captured.err


def test_cli_returns_error_for_missing_image(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    missing = tmp_path / "missing.png"

    exit_code = cli.main([str(missing)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "error:" in captured.err
    assert "Image not found" in captured.err


def test_cli_generates_replot_with_overlap_tolerance(
    capsys: pytest.CaptureFixture[str],
    image_2x3_path: Path,
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "replot_overlap.png"

    exit_code = cli.main(
        [
            str(image_2x3_path),
            "--generate-replot",
            "--output",
            str(output_path),
            "--seed",
            "7",
            "--overlap-tolerance",
            "0.2",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "generated_pieces=6" in captured.out
    assert output_path.exists()


def test_cli_rejects_invalid_overlap_tolerance(
    capsys: pytest.CaptureFixture[str],
    image_2x3_path: Path,
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "replot.png"

    # Test negative value
    exit_code = cli.main(
        [
            str(image_2x3_path),
            "--generate-replot",
            "--output",
            str(output_path),
            "--overlap-tolerance",
            "-0.1",
        ]
    )
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "overlap-tolerance must be in [0.0, 1.0]" in captured.err

    # Test value > 1.0
    exit_code = cli.main(
        [
            str(image_2x3_path),
            "--generate-replot",
            "--output",
            str(output_path),
            "--overlap-tolerance",
            "1.5",
        ]
    )
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "overlap-tolerance must be in [0.0, 1.0]" in captured.err
