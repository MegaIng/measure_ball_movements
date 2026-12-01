"""Parsers and basic signal helpers for MFAD CSV recordings and manual notes."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class StreamTiming:
    count: int
    duration_s: float
    sample_rate_hz: float
    dt_mean_ms: float
    dt_std_ms: float
    dt_min_ms: float
    dt_max_ms: float
    non_monotonic_count: int


@dataclass
class Recording:
    path: Path
    file_id: str
    mark: str
    calibration_lines: list[str]
    gravity_ms2: float | None
    declared_samples: int | None
    load_t_s: np.ndarray
    raw_load: np.ndarray
    load_n: np.ndarray
    imu_t_s: np.ndarray
    accel_x: np.ndarray
    accel_y: np.ndarray
    accel_z: np.ndarray
    duration_s: float
    load_timing: StreamTiming
    imu_timing: StreamTiming


@dataclass
class NoteEntry:
    file_id: str
    distance: float | None
    note: str = ""


@dataclass
class NotesDataset:
    path: Path
    title: str
    metadata_lines: list[str]
    columns: list[str]
    distance_unit: str | None
    ball_mass_kg: float | None
    ball_circumference_m: float | None
    entries: list[NoteEntry] = field(default_factory=list)


@dataclass
class PulseSummary:
    threshold_n: float
    peak_idx: int
    peak_time_s: float
    peak_load_n: float
    start_idx: int
    end_idx: int
    start_time_s: float
    end_time_s: float
    duration_ms: float
    sample_count: int
    impulse_ns: float


def _compute_timing(t_s: np.ndarray) -> StreamTiming:
    if t_s.size < 2:
        return StreamTiming(
            count=int(t_s.size),
            duration_s=0.0,
            sample_rate_hz=float("nan"),
            dt_mean_ms=float("nan"),
            dt_std_ms=float("nan"),
            dt_min_ms=float("nan"),
            dt_max_ms=float("nan"),
            non_monotonic_count=0,
        )
    dt_s = np.diff(t_s)
    dt_ms = dt_s * 1e3
    mean_dt_s = float(np.mean(dt_s))
    return StreamTiming(
        count=int(t_s.size),
        duration_s=float(t_s[-1] - t_s[0]),
        sample_rate_hz=(1.0 / mean_dt_s) if mean_dt_s > 0 else float("nan"),
        dt_mean_ms=float(np.mean(dt_ms)),
        dt_std_ms=float(np.std(dt_ms)),
        dt_min_ms=float(np.min(dt_ms)),
        dt_max_ms=float(np.max(dt_ms)),
        non_monotonic_count=int(np.sum(dt_s <= 0)),
    )


def load_recording(csv_path: str | Path) -> Recording:
    """Load an MFAD CSV recording without altering calibrated values."""
    path = Path(csv_path)
    calibration_lines: list[str] = []
    gravity_ms2: float | None = None
    declared_samples: int | None = None
    mark = "unknown"

    load_t_us: list[int] = []
    raw_load: list[int] = []
    load_n: list[float] = []

    imu_t_us: list[int] = []
    accel_x: list[float] = []
    accel_y: list[float] = []
    accel_z: list[float] = []

    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header_seen = False
        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if first.startswith("#"):
                if first.startswith("#  ") or first.startswith("#load-cell"):
                    clean = first.lstrip("#").strip()
                    calibration_lines.append(clean)
                    g_match = re.search(r"at\s+(\d+(?:\.\d+)?)\s*m/s\^2", clean)
                    if g_match:
                        gravity_ms2 = float(g_match.group(1))
                elif first.endswith(" samples"):
                    token = first.lstrip("#").split()[0]
                    if token.isdigit():
                        declared_samples = int(token)
                elif first in ("#marked as success", "#marked as failure", "#not marked"):
                    mark = first.lstrip("#")
                continue

            if not header_seen:
                header_seen = True
                if "time" in first.lower():
                    continue

            t_us = int(row[0])
            if row[1] != "":
                load_t_us.append(t_us)
                raw_load.append(int(row[1]))
                load_n.append(float(row[2]))
            else:
                imu_t_us.append(t_us)
                accel_x.append(float(row[3]))
                accel_y.append(float(row[4]))
                accel_z.append(float(row[5]))

    all_starts = [arr[0] for arr in (load_t_us, imu_t_us) if arr]
    all_ends = [arr[-1] for arr in (load_t_us, imu_t_us) if arr]
    t0 = min(all_starts) if all_starts else 0
    t_end = max(all_ends) if all_ends else t0

    load_t_arr = (np.asarray(load_t_us, dtype=np.float64) - t0) / 1e6
    imu_t_arr = (np.asarray(imu_t_us, dtype=np.float64) - t0) / 1e6

    return Recording(
        path=path,
        file_id=path.stem,
        mark=mark,
        calibration_lines=calibration_lines,
        gravity_ms2=gravity_ms2,
        declared_samples=declared_samples,
        load_t_s=load_t_arr,
        raw_load=np.asarray(raw_load, dtype=np.int64),
        load_n=np.asarray(load_n, dtype=np.float64),
        imu_t_s=imu_t_arr,
        accel_x=np.asarray(accel_x, dtype=np.float64),
        accel_y=np.asarray(accel_y, dtype=np.float64),
        accel_z=np.asarray(accel_z, dtype=np.float64),
        duration_s=(t_end - t0) / 1e6,
        load_timing=_compute_timing(load_t_arr),
        imu_timing=_compute_timing(imu_t_arr),
    )


def _parse_mass_kg(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(kg|g)\b", text, flags=re.IGNORECASE)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).lower()
    return val if unit == "kg" else val / 1000.0


def _parse_length_m(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(cm|mm|m)\b", text, flags=re.IGNORECASE)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "m":
        return val
    if unit == "cm":
        return val / 100.0
    return val / 1000.0


def load_notes(notes_path: str | Path) -> NotesDataset:
    """Parse a manual measurement notes file.

    Accepts leading metadata lines (e.g. 'field: ...', 'ball: 168g ...'),
    a column header line (e.g. 'file distance (m)'), and data lines of the form
    '<file_id> <float_distance> [optional note]'.
    """
    path = Path(notes_path)
    header_lines: list[str] = []
    entries: list[NoteEntry] = []

    with path.open("r", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh]

    data_started = False
    for line_no, line in enumerate(lines, start=1):
        if not line:
            continue
        parts = line.split(maxsplit=2)
        parsed_dist: float | None = None
        is_placeholder = False
        if len(parts) >= 2:
            if parts[1] in ("-", "--", "---", "na", "n/a", "NA", "N/A"):
                is_placeholder = True
            else:
                try:
                    parsed_dist = float(parts[1])
                except ValueError:
                    parsed_dist = None

        if parsed_dist is not None or (data_started and is_placeholder):
            data_started = True
            note = parts[2].strip() if len(parts) > 2 else ""
            entries.append(NoteEntry(file_id=parts[0], distance=parsed_dist, note=note))
        elif not data_started:
            header_lines.append(line)
        else:
            raise ValueError(f"Could not parse data line {line_no} in {path}: {line!r}")

    columns: list[str] = []
    distance_unit: str | None = None
    metadata_lines = list(header_lines)
    if metadata_lines and metadata_lines[-1].lower().startswith("file "):
        col_line = metadata_lines.pop()
        columns = col_line.split()
        unit_match = re.search(r"\(([^)]+)\)", col_line)
        if unit_match:
            distance_unit = unit_match.group(1).strip()

    title = ""
    ball_mass_kg: float | None = None
    ball_circumference_m: float | None = None
    for mline in metadata_lines:
        low = mline.lower()
        if low.startswith("field:"):
            title = mline.split(":", 1)[1].strip()
        elif not title and ":" not in mline:
            title = mline
        if low.startswith("ball:"):
            ball_mass_kg = _parse_mass_kg(mline)
            ball_circumference_m = _parse_length_m(mline)

    if not title and metadata_lines:
        title = metadata_lines[0]

    return NotesDataset(
        path=path,
        title=title,
        metadata_lines=metadata_lines,
        columns=columns,
        distance_unit=distance_unit,
        ball_mass_kg=ball_mass_kg,
        ball_circumference_m=ball_circumference_m,
        entries=entries,
    )


def resolve_recording_path(recordings_dir: Path, file_id: str) -> Path:
    """Resolve a note file_id (e.g. '08' or '08.csv') inside recordings_dir."""
    candidate = recordings_dir / (file_id if file_id.lower().endswith(".csv") else f"{file_id}.csv")
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Recording for ID {file_id!r} not found at {candidate}")


def extract_main_pulse(rec: Recording, threshold_n: float = 0.0) -> PulseSummary:
    """Isolate the contiguous interval around the global load peak where load > threshold_n.

    Returns the peak load, interval bounds, duration, sample count, and trapezoidal impulse
    of (load - threshold_n) over that interval.
    """
    if rec.load_n.size == 0:
        raise ValueError(f"Recording {rec.path} contains no load-cell samples.")

    peak_idx = int(np.argmax(rec.load_n))
    peak_load = float(rec.load_n[peak_idx])

    start_idx = peak_idx
    while start_idx > 0 and rec.load_n[start_idx] > threshold_n:
        start_idx -= 1

    end_idx = peak_idx
    n = rec.load_n.size
    while end_idx < n - 1 and rec.load_n[end_idx] > threshold_n:
        end_idx += 1

    seg_t = rec.load_t_s[start_idx : end_idx + 1]
    seg_f = np.maximum(rec.load_n[start_idx : end_idx + 1] - threshold_n, 0.0)
    impulse_ns = float(np.trapezoid(seg_f, seg_t)) if seg_t.size >= 2 else 0.0

    return PulseSummary(
        threshold_n=threshold_n,
        peak_idx=peak_idx,
        peak_time_s=float(rec.load_t_s[peak_idx]),
        peak_load_n=peak_load,
        start_idx=start_idx,
        end_idx=end_idx,
        start_time_s=float(rec.load_t_s[start_idx]),
        end_time_s=float(rec.load_t_s[end_idx]),
        duration_ms=float((rec.load_t_s[end_idx] - rec.load_t_s[start_idx]) * 1e3),
        sample_count=int(end_idx - start_idx + 1),
        impulse_ns=impulse_ns,
    )
