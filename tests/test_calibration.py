"""Tests for tools.analyze_calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tools.analyze_calibration import main as cal_main
from tools.analyze_calibration import run_calibration


def test_run_calibration_recovers_exact_offset_and_head_mass(
    synthetic_series: tuple[Path, Path], tmp_path: Path
) -> None:
    series_dir, notes_path = synthetic_series
    out_plot = tmp_path / "cal.png"

    c0, mx, r2, rmse = run_calibration(
        cal_specs=[
            (series_dir / "08.csv", None),
            (series_dir / "09.csv", 5.0),
            (series_dir / "0A.csv", None),  # empty file should be skipped gracefully
        ],
        check_notes_path=notes_path,
        recordings_dir=series_dir,
        out_path=out_plot,
    )

    assert c0 == pytest.approx(-0.2, abs=1e-2)
    assert mx == pytest.approx(-0.35, abs=1e-2)
    assert r2 > 0.999
    assert rmse < 0.05
    assert out_plot.is_file() and out_plot.stat().st_size > 0


def test_calibration_cli_with_series_and_error(
    synthetic_series: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, notes_path = synthetic_series
    out_plot = tmp_path / "cal_cli.png"

    monkeypatch.setattr(
        sys, "argv", ["analyze_calibration", "--series", str(notes_path), "--out", str(out_plot)]
    )
    cal_main()
    assert out_plot.is_file()

    monkeypatch.setattr(sys, "argv", ["analyze_calibration"])
    with pytest.raises(SystemExit):
        cal_main()
