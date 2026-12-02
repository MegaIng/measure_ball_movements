"""Integration tests for CLI workflows: summarize_dir, inspect_recording, new_series, run_series."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from tools.inspect_recording import main as inspect_main
from tools.new_series import main as new_series_main
from tools.run_series import main as run_series_main
from tools.summarize_dir import main as summarize_main


def test_summarize_dir_handles_valid_and_empty_csvs(
    synthetic_series: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    series_dir, _ = synthetic_series
    monkeypatch.setattr(sys, "argv", ["summarize_dir", str(series_dir)])
    summarize_main()
    out = capsys.readouterr().out
    assert "01" in out
    assert "(empty / no load-cell samples)" in out

    # Empty directory raises SystemExit
    empty_dir = series_dir.parent / "no_csvs"
    empty_dir.mkdir()
    monkeypatch.setattr(sys, "argv", ["summarize_dir", str(empty_dir)])
    with pytest.raises(SystemExit):
        summarize_main()


def test_inspect_recording_writes_plot(
    synthetic_series: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    series_dir, _ = synthetic_series
    out_plot = tmp_path / "inspect_01.png"
    monkeypatch.setattr(
        sys, "argv", ["inspect_recording", str(series_dir / "01.csv"), "--out", str(out_plot)]
    )
    inspect_main()
    out = capsys.readouterr().out
    assert "Load stream:" in out
    assert "IMU stream:" in out
    assert out_plot.is_file() and out_plot.stat().st_size > 0


def test_new_series_scaffolding_validation_and_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    rec_root = tmp_path / "recordings"
    monkeypatch.setattr(
        sys, "argv", ["new_series", "floor_test", "--recordings-root", str(rec_root)]
    )
    new_series_main()
    out = capsys.readouterr().out
    assert (rec_root / "floor_test" / "notes.txt").is_file()
    # Verify step order: experiments/notes before copying CSVs
    assert out.index("Run the experiments") < out.index("Copy the MFAD .csv")

    # Reject overwrite without --force
    with pytest.raises(SystemExit, match="already exists"):
        new_series_main()

    # Succeed with --force
    monkeypatch.setattr(
        sys, "argv", ["new_series", "floor_test", "--recordings-root", str(rec_root), "--force"]
    )
    new_series_main()

    # Reject invalid name
    monkeypatch.setattr(
        sys, "argv", ["new_series", "bad/name", "--recordings-root", str(rec_root)]
    )
    with pytest.raises(SystemExit, match="Invalid series name"):
        new_series_main()


def test_run_series_single_all_and_cross_series_summary(
    synthetic_series: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    series_dir, _ = synthetic_series
    rec_root = series_dir.parent
    out_root = tmp_path / "analysis_output"

    # Duplicate into a second series to exercise --all cross-series summary
    series2 = rec_root / "synth_turf_2"
    shutil.copytree(series_dir, series2)

    # Single series run
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_series",
            "synth_turf",
            "--recordings-root",
            str(rec_root),
            "--output-root",
            str(out_root),
        ],
    )
    run_series_main()
    out1 = capsys.readouterr().out
    assert "Empty (0-byte) CSVs: 0A" in out1
    assert "Unlogged CSVs (not in notes.txt): 0B" in out1
    assert (out_root / "synth_turf" / "calibration.png").is_file()
    assert (out_root / "synth_turf" / "model_fits.png").is_file()

    # --all run across both series
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_series", "--all", "--recordings-root", str(rec_root), "--output-root", str(out_root)],
    )
    run_series_main()
    out_all = capsys.readouterr().out
    assert "CROSS-SERIES SUMMARY" in out_all
    assert "synth_turf" in out_all
    assert "synth_turf_2" in out_all

    # No args raises SystemExit listing available series
    monkeypatch.setattr(sys, "argv", ["run_series", "--recordings-root", str(rec_root)])
    with pytest.raises(SystemExit, match="synth_turf"):
        run_series_main()
