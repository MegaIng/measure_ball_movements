"""Shared synthetic MFAD data builders for pytest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def write_mfad_csv(
    path: Path,
    load_t_s: np.ndarray,
    load_n: np.ndarray,
    imu_t_s: np.ndarray,
    accel_x: np.ndarray,
    accel_y: np.ndarray | None = None,
    accel_z: np.ndarray | None = None,
    mark: str = "#marked as success",
    gravity: float = 9.814,
    t0_us: int = 1_000_000,
) -> Path:
    """Write a synthetic MFAD-formatted CSV file with interleaved load and IMU rows."""
    if accel_y is None:
        accel_y = np.zeros_like(accel_x)
    if accel_z is None:
        accel_z = np.full_like(accel_x, gravity)

    rows: list[tuple[int, str]] = []
    for t, f in zip(load_t_s, load_n):
        t_us = t0_us + int(round(float(t) * 1e6))
        raw = int(round(12407.0 - f * 22484.0 / gravity))
        rows.append((t_us, f"{t_us},{raw},{f:.6f},,,\n"))
    for t, ax, ay, az in zip(imu_t_s, accel_x, accel_y, accel_z):
        t_us = t0_us + int(round(float(t) * 1e6))
        rows.append((t_us, f"{t_us},,,{ax:.6f},{ay:.6f},{az:.6f}\n"))
    rows.sort(key=lambda r: r[0])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("#load-cell calibration:\n")
        fh.write("#  0N = 12407.00\n")
        fh.write(f"#  1000g at {gravity:.3f} m/s^2 = 22484.00\n")
        fh.write(f"#{len(rows)} samples\n")
        fh.write(f"{mark}\n")
        fh.write("#name time raw_load load time acceleration_X acceleration_Y acceleration_Z\n")
        fh.write("#datatype integer integer float float float\n")
        fh.write(
            "time (us),raw_load,load (N),acceleration_X (m/s^2),"
            "acceleration_Y (m/s^2),acceleration_Z (m/s^2)\n"
        )
        for _, line in rows:
            fh.write(line)
    return path


def make_kick_csv(
    path: Path,
    peak_n: float,
    pulse_dur_s: float = 0.012,
    baseline_n: float = -0.2,
    t_peak_s: float = 0.25,
    duration_s: float = 0.5,
    load_fs: float = 2000.0,
    imu_fs: float = 400.0,
    c0: float = -0.2,
    mx: float = -0.35,
    mark: str = "#marked as success",
) -> Path:
    """Create a synthetic kick CSV with a half-sine force pulse above baseline_n."""
    load_t = np.arange(0.0, duration_s, 1.0 / load_fs)
    imu_t = np.arange(0.0, duration_s, 1.0 / imu_fs)

    load_n = np.full_like(load_t, baseline_n)
    half = pulse_dur_s / 2.0
    in_pulse = (load_t >= t_peak_s - half) & (load_t <= t_peak_s + half)
    phase = (load_t[in_pulse] - (t_peak_s - half)) / pulse_dur_s
    load_n[in_pulse] = baseline_n + peak_n * np.sin(np.pi * phase)

    # Consistent resting accel_x corresponding to baseline_n = c0 + mx * ax
    ax_rest = (baseline_n - c0) / mx if mx != 0 else 0.0
    accel_x = np.full_like(imu_t, ax_rest)
    in_imu_pulse = (imu_t >= t_peak_s - half) & (imu_t <= t_peak_s + half)
    accel_x[in_imu_pulse] = ax_rest + 10.0

    return write_mfad_csv(path, load_t, load_n, imu_t, accel_x, mark=mark)


def make_cal_csv(
    path: Path,
    c0: float = -0.2,
    mx: float = -0.35,
    include_spike: bool = False,
    duration_s: float = 0.6,
    load_fs: float = 2000.0,
    imu_fs: float = 400.0,
) -> Path:
    """Create a synthetic orientation/swing calibration CSV obeying load = c0 + mx * ax."""
    load_t = np.arange(0.0, duration_s, 1.0 / load_fs)
    imu_t = np.arange(0.0, duration_s, 1.0 / imu_fs)

    def ax_fn(t: np.ndarray) -> np.ndarray:
        return np.where(t < duration_s / 3, 0.0, np.where(t < 2 * duration_s / 3, -9.814, 9.814))

    accel_x = ax_fn(imu_t)
    load_n = c0 + mx * ax_fn(load_t)
    if include_spike:
        spike_mask = (load_t >= 0.25) & (load_t <= 0.30)
        load_n[spike_mask] = 12.0
    return write_mfad_csv(path, load_t, load_n, imu_t, accel_x)


@pytest.fixture
def synthetic_series(tmp_path: Path) -> tuple[Path, Path]:
    """Create a synthetic measurement series with 5 kicks, 1 excluded kick, 1 skip, 2 cal runs, 1 empty CSV."""
    series_dir = tmp_path / "recordings" / "synth_turf"
    series_dir.mkdir(parents=True)

    # Half-sine pulse of peak F and duration T has exact integral J = (2/pi) * F * T.
    # For T=0.012s, J ~ 0.007639 * F. Choose distances d = 25 * J^2.
    c0, mx = -0.2, -0.35
    kicks = [
        ("01", 20.0, 0.55, ""),
        ("02", 30.0, 1.25, ""),
        ("03", 40.0, 2.20, "(slight bounce)"),
        ("04", 50.0, 3.50, "[reverse] opposite direction"),
        ("05", 60.0, 5.10, ""),
        ("06", 80.0, 1.00, "[exclude] hit floor"),
    ]
    for fid, pk, _, _ in kicks:
        make_kick_csv(series_dir / f"{fid}.csv", peak_n=pk, baseline_n=-0.2, c0=c0, mx=mx)

    make_kick_csv(series_dir / "07.csv", peak_n=15.0, mark="#marked as failure")
    make_cal_csv(series_dir / "08.csv", c0=c0, mx=mx, include_spike=False)
    make_cal_csv(series_dir / "09.csv", c0=c0, mx=mx, include_spike=True)
    (series_dir / "0A.csv").write_text("", encoding="utf-8")  # empty 0-byte CSV
    make_kick_csv(series_dir / "0B.csv", peak_n=25.0)  # unlogged CSV

    notes_path = series_dir / "notes.txt"
    notes_lines = [
        "# Synthetic test series",
        "field: synthetic turf",
        "date: 2026-12-02",
        "ball_mass: 168g",
        "ball_circumference: 43cm",
        "distance_unit: m",
        "custom_surface_note: dry synthetic test",
        "",
        "--- measurements ---",
        "# file  distance_or_type  notes",
    ]
    for fid, _, dist, note in kicks:
        notes_lines.append(f"{fid}  {dist}  {note}".rstrip())
    notes_lines.extend(
        [
            "07  skip  bad run",
            "08  cal   air swing",
            "09  cal   max_load=5N  static hold with ceiling bump",
            "0C  ---   reference note without distance",
        ]
    )
    notes_path.write_text("\n".join(notes_lines) + "\n", encoding="utf-8")
    return series_dir, notes_path
