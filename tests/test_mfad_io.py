"""Unit tests for tools.mfad_io."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import make_kick_csv, write_mfad_csv
from tools.mfad_io import (
    discover_series,
    extract_main_pulse,
    find_notes_file,
    load_notes,
    load_recording,
    resolve_recording_path,
)


def test_load_recording_parses_metadata_streams_and_timing(tmp_path: Path) -> None:
    csv_path = make_kick_csv(tmp_path / "01.csv", peak_n=40.0, duration_s=0.2, mark="#marked as failure")
    rec = load_recording(csv_path)

    assert rec.file_id == "01"
    assert rec.mark == "marked as failure"
    assert rec.gravity_ms2 == pytest.approx(9.814)
    assert rec.declared_samples == rec.load_timing.count + rec.imu_timing.count
    assert rec.load_timing.sample_rate_hz == pytest.approx(2000.0, rel=1e-2)
    assert rec.imu_timing.sample_rate_hz == pytest.approx(400.0, rel=1e-2)
    assert rec.load_timing.non_monotonic_count == 0
    assert rec.imu_timing.non_monotonic_count == 0
    assert rec.duration_s == pytest.approx(0.2, abs=0.01)


def test_load_recording_empty_file_and_non_monotonic(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    rec_empty = load_recording(empty)
    assert rec_empty.load_n.size == 0
    assert rec_empty.imu_t_s.size == 0
    assert math.isnan(rec_empty.load_timing.sample_rate_hz)

    # Non-monotonic timestamps check
    bad = tmp_path / "bad_dt.csv"
    write_mfad_csv(
        bad,
        load_t_s=np.array([0.0, 0.001, 0.001]),
        load_n=np.array([0.0, 1.0, 0.5]),
        imu_t_s=np.array([0.0]),
        accel_x=np.array([0.0]),
    )
    rec_bad = load_recording(bad)
    assert rec_bad.load_timing.non_monotonic_count == 1
    assert math.isnan(rec_bad.imu_timing.sample_rate_hz)


def test_extract_main_pulse_analytic_half_sine(tmp_path: Path) -> None:
    peak_n = 50.0
    dur_s = 0.020
    csv_path = make_kick_csv(
        tmp_path / "pulse.csv", peak_n=peak_n, pulse_dur_s=dur_s, baseline_n=0.0, load_fs=5000.0
    )
    rec = load_recording(csv_path)
    pulse = extract_main_pulse(rec, threshold_n=0.0)

    expected_impulse = (2.0 / math.pi) * peak_n * dur_s
    assert pulse.peak_load_n == pytest.approx(peak_n, rel=1e-3)
    assert pulse.duration_ms == pytest.approx(dur_s * 1e3, abs=0.6)
    assert pulse.impulse_ns == pytest.approx(expected_impulse, rel=1e-2)


def test_extract_main_pulse_raises_on_empty(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    rec = load_recording(empty)
    with pytest.raises(ValueError, match="no load-cell samples"):
        extract_main_pulse(rec)


def test_load_notes_template_and_new_format(tmp_path: Path) -> None:
    template_ds = load_notes(Path("templates/notes.txt"))
    assert template_ds.distance_unit == "m"
    assert template_ds.entries == []

    notes_file = tmp_path / "notes.txt"
    notes_file.write_text(
        "\n".join(
            [
                "# header comment",
                "field: lab floor",
                "ball_mass: 0.2kg",
                "ball_circumference: 450mm",
                "distance_unit: m",
                "custom_field: extra info",
                "empty_field:",
                "",
                "--- measurements ---",
                "# comment inside measurements",
                "01  1.5",
                "02  2.2  [reverse] note with #hash inside",
                "03  1.8  dir=reverse",
                "04  1.1  [exclude] bumped wall",
                "05  skip  misfire",
                "06  cal   max_load=4.5N  static hold",
                "07  ---   reference only",
            ]
        ),
        encoding="utf-8",
    )
    ds = load_notes(notes_file)
    assert ds.title == "lab floor"
    assert ds.ball_mass_kg == pytest.approx(0.2)
    assert ds.ball_circumference_m == pytest.approx(0.45)
    assert ds.distance_unit == "m"
    assert ds.metadata["custom_field"] == "extra info"
    assert "empty_field" not in ds.metadata

    active = ds.kick_entries()
    assert [e.file_id for e in active] == ["01", "02", "03"]
    assert active[1].is_reverse and active[1].note == "note with #hash inside"
    assert active[2].is_reverse
    assert [e.file_id for e in ds.kick_entries(include_excluded=True)] == ["01", "02", "03", "04"]
    assert [e.file_id for e in ds.excluded_entries()] == ["04", "05"]
    assert [e.file_id for e in ds.calibration_entries()] == ["06"]
    assert ds.calibration_entries()[0].max_load_n == pytest.approx(4.5)


@pytest.mark.parametrize(
    ("content", "err_match"),
    [
        ("field: old grass\nfile distance(m) note\n0B 2.1\n", "Expected 'key: value' metadata"),
        (": orphan value\n", "Empty metadata key"),
        ("field: A\nfield: B\n", "Duplicate metadata key"),
        ("ball_mass: 0,168kg\n", "decimal separator"),
        ("ball_mass: 168\n", "Invalid ball_mass"),
        ("ball_mass: ~168g\n", "Invalid ball_mass"),
        ("ball_mass: 0g\n", "mass must be positive"),
        ("ball_circumference: 0,43m\n", "decimal separator"),
        ("ball_circumference: 43\n", "Invalid ball_circumference"),
        ("ball_circumference: 0cm\n", "length must be positive"),
        ("--- measurements ---\n01 2,1\n", "decimal separator"),
        ("--- measurements ---\n01 not_a_number\n", "Could not parse distance/type"),
        ("--- measurements ---\n01 0\n", "positive finite number"),
        ("--- measurements ---\n01 -1.5\n", "positive finite number"),
        ("--- measurements ---\n01 nan\n", "positive finite number"),
        ("--- measurements ---\n01\n", "Could not parse measurement line"),
        ("--- measurements ---\n01 1.5\n01 2.0\n", "Duplicate file ID"),
        ("--- measurements ---\n01 cal max_load=5,5N\n", "decimal separator"),
        ("--- measurements ---\n01 cal max_load=abc\n", "Invalid max_load"),
        ("--- measurements ---\n01 cal max_load=0N\n", "must be positive"),
        ("--- measurements ---\n01 1.5 [reverse\n", "Unmatched"),
        ("--- measurements ---\n01 1.5 []\n", "Empty tag"),
        ("--- measurements ---\n01 1.5 dir=backwards\n", "Unrecognized dir="),
        ("--- measurements ---\n01 1.5 dir=90,5\n", "decimal separator"),
        ("--- measurements ---\n01 1.5 dir=361\n", "Out-of-range dir="),
        ("--- measurements ---\n01 1.5 dir=-361\n", "Out-of-range dir="),
    ],
)
def test_load_notes_rejects_ambiguous_or_invalid_human_input(
    tmp_path: Path, content: str, err_match: str
) -> None:
    p = tmp_path / "notes.txt"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=err_match):
        load_notes(p)


@pytest.mark.parametrize(
    ("dir_expr", "expected_deg", "expected_reverse"),
    [
        ("forward", 0.0, False),
        ("0", 0.0, False),
        ("45", 45.0, False),
        ("90", 90.0, False),
        ("-90", -90.0, False),
        ("90deg", 90.0, False),
        ("90°", 90.0, False),
        ("134.9", 134.9, False),
        ("135", 135.0, True),
        ("180", 180.0, True),
        ("-180", -180.0, True),
        ("200", 200.0, True),
        ("225", 225.0, True),
        ("-150", -150.0, True),
        ("reverse", 180.0, True),
        ("270", 270.0, False),
        ("360", 360.0, False),
        ("-360", -360.0, False),
    ],
)
def test_load_notes_arbitrary_dir_angles(
    tmp_path: Path, dir_expr: str, expected_deg: float, expected_reverse: bool
) -> None:
    p = tmp_path / "notes.txt"
    p.write_text(f"--- measurements ---\n01 1.5 dir={dir_expr}\n", encoding="utf-8")
    entry = load_notes(p).kick_entries()[0]
    assert entry.direction_deg == pytest.approx(expected_deg)
    assert entry.is_reverse is expected_reverse


def test_series_discovery_and_path_resolution(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    s1 = root / "floor_a"
    s2 = root / "floor_b"
    s_empty = root / "empty_dir"
    s_other_txt = root / "other_txt"
    for d in (s1, s2, s_empty, s_other_txt):
        d.mkdir(parents=True)

    (s1 / "notes.txt").write_text("field: A\n", encoding="utf-8")
    (s2 / "notes.txt").write_text("field: B\n", encoding="utf-8")
    (s_other_txt / "something.txt").write_text("", encoding="utf-8")
    (s1 / "01.csv").write_text("", encoding="utf-8")

    discovered = discover_series(root)
    assert [name for name, _, _ in discovered] == ["floor_a", "floor_b"]
    assert discover_series(tmp_path / "nonexistent") == []

    assert find_notes_file("floor_a", recordings_root=root) == ("floor_a", s1 / "notes.txt", s1)
    assert find_notes_file(s2, recordings_root=root) == ("floor_b", s2 / "notes.txt", s2)
    assert find_notes_file(s1 / "notes.txt", recordings_root=root) == ("floor_a", s1 / "notes.txt", s1)

    with pytest.raises(FileNotFoundError, match="No notes.txt"):
        find_notes_file(s_empty, recordings_root=root)
    with pytest.raises(FileNotFoundError, match="No notes.txt"):
        find_notes_file(s_other_txt, recordings_root=root)
    with pytest.raises(FileNotFoundError):
        find_notes_file("does_not_exist", recordings_root=root)

    assert resolve_recording_path(s1, "01") == s1 / "01.csv"
    assert resolve_recording_path(s1, "01.csv") == s1 / "01.csv"
    with pytest.raises(FileNotFoundError):
        resolve_recording_path(s1, "99")
