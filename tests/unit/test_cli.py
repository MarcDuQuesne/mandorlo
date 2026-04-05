"""Unit tests for mandorlo CLI piece-count detection command."""

from pathlib import Path

import pytest

from mandorlo import cli


def test_cli_detects_6_pieces_for_2x3_fixture(
    capsys: pytest.CaptureFixture[str], image_2x3_path: Path
) -> None:
    exit_code = cli.main([str(image_2x3_path), "--min-area", "500"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "detected_pieces=6" in captured.out


def test_cli_returns_error_for_missing_image(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    missing = tmp_path / "missing.png"

    exit_code = cli.main([str(missing)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "error:" in captured.err
    assert "Image not found" in captured.err
