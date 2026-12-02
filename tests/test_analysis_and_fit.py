"""Tests for tools.analyze_notes and tools.fit_distance_model."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

from tools.analyze_notes import main as analyze_main
from tools.analyze_notes import run_analyze
from tools.fit_distance_model import main as fit_main
from tools.fit_distance_model import run_fit


def test_run_analyze_outputs_summary_and_plots(
    synthetic_series: tuple[Path, Path], tmp_path: Path
) -> None:
    _, notes_path = synthetic_series
    out_dir = tmp_path / "out_analyze"

    samples = run_analyze(notes_path, out_dir=out_dir)
    # 5 active kicks (06 is [exclude], 07 is skip, 08/09 are cal, 0C is ---)
    assert [s.entry.file_id for s in samples] == ["01", "02", "03", "04", "05"]
    assert samples[3].entry.is_reverse
    assert all(s.implied_v0_ms is not None and s.implied_mu_eff is not None for s in samples)

    for fname in ("summary.csv", "waveforms_zoomed.png", "waveforms_full.png", "strength_vs_distance.png"):
        f = out_dir / fname
        assert f.is_file() and f.stat().st_size > 0

    with (out_dir / "summary.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5
    assert rows[3]["is_reverse"] == "1"

    # Including [exclude] adds recording 06
    samples_all = run_analyze(notes_path, include_excluded=True)
    assert [s.entry.file_id for s in samples_all] == ["01", "02", "03", "04", "05", "06"]


def test_analyze_cli_entrypoint(
    synthetic_series: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, notes_path = synthetic_series
    out_dir = tmp_path / "cli_analyze"
    monkeypatch.setattr(sys, "argv", ["analyze_notes", str(notes_path), "--out-dir", str(out_dir)])
    analyze_main()
    assert (out_dir / "summary.csv").is_file()


def test_run_fit_models_loocv_and_plots(
    synthetic_series: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, notes_path = synthetic_series
    out_dir = tmp_path / "out_fit"

    summary = run_fit(notes_path, baseline_mode="c0", out_dir=out_dir)
    captured = capsys.readouterr().out

    assert summary.n_kicks == 5
    assert summary.calibration is not None
    assert summary.calibration.c0_n == pytest.approx(-0.2, abs=1e-2)
    assert summary.quad_model.r2 > 0.99
    assert summary.best_model.loocv_rmse_m < 0.2
    assert "Direction check" in captured
    assert "Inverse lookup" in captured

    for fname in (
        "model_comparison.csv",
        "compensation_comparison.png",
        "model_fits.png",
        "residuals.png",
    ):
        f = out_dir / fname
        assert f.is_file() and f.stat().st_size > 0


def test_fit_cli_and_no_cal_mode(
    synthetic_series: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, notes_path = synthetic_series
    out_dir = tmp_path / "cli_fit"
    monkeypatch.setattr(
        sys,
        "argv",
        ["fit_distance_model", str(notes_path), "--no-cal", "--baseline-mode", "pre", "--out-dir", str(out_dir)],
    )
    fit_main()
    assert (out_dir / "model_comparison.csv").is_file()
