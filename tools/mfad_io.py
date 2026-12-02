"""Parsers and basic signal helpers for MFAD CSV recordings and manual notes."""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_RECORDINGS_ROOT = Path("recordings")
DEFAULT_OUTPUT_ROOT = Path("analysis_output")

_TAG_RE = re.compile(r"\[([^\[\]]*)\]")
_ATTR_RE = re.compile(r"(?<!\S)([A-Za-z_][A-Za-z0-9_-]*)=([^\s]+)")
_SECTION_RE = re.compile(r"^-{2,}\s*measurements\s*-{2,}$", flags=re.IGNORECASE)
_NAMED_DIRS = {
    "forward": 0.0,
    "fwd": 0.0,
    "reverse": 180.0,
    "rev": 180.0,
}
_PLACEHOLDER_TYPES = {
    "cal": "cal",
    "skip": "skip",
    "bad": "skip",
    "---": "ref",
    "ref": "ref",
}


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
    kind: str = "kick"
    tags: list[str] = field(default_factory=list)
    attrs: dict[str, str] = field(default_factory=dict)

    @property
    def is_calibration(self) -> bool:
        return self.kind == "cal"

    @property
    def is_excluded(self) -> bool:
        return self.kind == "skip" or "exclude" in self.tags or "bad" in self.tags

    @property
    def direction_deg(self) -> float | None:
        raw = self.attrs.get("dir")
        if raw is not None:
            return _parse_dir_deg(raw, self.file_id)
        if "reverse" in self.tags:
            return 180.0
        return None

    @property
    def is_reverse(self) -> bool:
        deg = self.direction_deg
        if deg is None:
            return False
        # Angular distance from forward (0 deg) in [0, 180]; treat within 45 deg of 180 as reverse.
        wrapped = ((deg + 180.0) % 360.0) - 180.0
        return abs(wrapped) >= 135.0

    @property
    def max_load_n(self) -> float | None:
        raw = self.attrs.get("max_load")
        if raw is None:
            return None
        return _parse_max_load_n(raw, self.file_id)


@dataclass
class NotesDataset:
    path: Path
    title: str
    metadata: dict[str, str]
    metadata_lines: list[str]
    distance_unit: str | None
    ball_mass_kg: float | None
    ball_circumference_m: float | None
    entries: list[NoteEntry] = field(default_factory=list)

    def kick_entries(self, include_excluded: bool = False) -> list[NoteEntry]:
        return [
            e
            for e in self.entries
            if e.distance is not None and (include_excluded or not e.is_excluded)
        ]

    def calibration_entries(self) -> list[NoteEntry]:
        return [e for e in self.entries if e.is_calibration]

    def excluded_entries(self) -> list[NoteEntry]:
        return [e for e in self.entries if e.is_excluded]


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
            if row[3] != "":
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


def _comma_hint(text: str) -> str:
    return " (use '.' as decimal separator, not ',')" if "," in text else ""


def _parse_mass_kg(text: str) -> float:
    clean = text.strip()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(kg|g)", clean, flags=re.IGNORECASE)
    if not match:
        raise ValueError(
            f"Invalid ball_mass {text!r}: expected a positive number with unit 'g' or 'kg' "
            f"(e.g. '168g' or '0.168kg'){_comma_hint(clean)}"
        )
    val = float(match.group(1))
    if val <= 0:
        raise ValueError(f"Invalid ball_mass {text!r}: mass must be positive")
    unit = match.group(2).lower()
    return val if unit == "kg" else val / 1000.0


def _parse_length_m(text: str) -> float:
    clean = text.strip()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(cm|mm|m)", clean, flags=re.IGNORECASE)
    if not match:
        raise ValueError(
            f"Invalid ball_circumference {text!r}: expected a positive number with unit "
            f"'mm', 'cm', or 'm' (e.g. '43cm' or '0.43m'){_comma_hint(clean)}"
        )
    val = float(match.group(1))
    if val <= 0:
        raise ValueError(f"Invalid ball_circumference {text!r}: length must be positive")
    unit = match.group(2).lower()
    if unit == "m":
        return val
    if unit == "cm":
        return val / 100.0
    return val / 1000.0


def _parse_max_load_n(raw: str, file_id: str) -> float:
    clean = raw.strip()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*n?", clean, flags=re.IGNORECASE)
    if not match:
        raise ValueError(
            f"Invalid max_load attribute {raw!r} on entry {file_id!r}: "
            f"expected a positive number in Newtons (e.g. '5N'){_comma_hint(clean)}"
        )
    val = float(match.group(1))
    if val <= 0:
        raise ValueError(f"Invalid max_load attribute {raw!r} on entry {file_id!r}: must be positive")
    return val


def _parse_dir_deg(raw: str, file_id: str) -> float:
    clean = raw.strip()
    low = clean.lower()
    if low in _NAMED_DIRS:
        return _NAMED_DIRS[low]
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*(?:deg|°)?", clean, flags=re.IGNORECASE)
    if not match:
        raise ValueError(
            f"Unrecognized dir={raw!r} on entry {file_id!r}: expected 'forward', 'reverse', "
            f"or an angle in degrees between -360 and 360 (e.g. 'dir=90'){_comma_hint(clean)}"
        )
    deg = float(match.group(1))
    if not (-360.0 <= deg <= 360.0):
        raise ValueError(
            f"Out-of-range dir={raw!r} on entry {file_id!r}: angle must be between -360 and 360"
        )
    return deg


def _parse_inline_note(raw_note: str, file_id: str) -> tuple[str, list[str], dict[str, str]]:
    """Extract [tags] and key=value pairs while leaving remaining note text intact."""
    tags: list[str] = []
    for m in _TAG_RE.finditer(raw_note):
        tag = m.group(1).strip().lower()
        if not tag:
            raise ValueError(f"Empty tag '[]' on entry {file_id!r}")
        tags.append(tag)
    without_tags = _TAG_RE.sub("", raw_note)
    if "[" in without_tags or "]" in without_tags:
        raise ValueError(f"Unmatched '[' or ']' in note on entry {file_id!r}: {raw_note!r}")

    attrs: dict[str, str] = {}
    for m in _ATTR_RE.finditer(without_tags):
        attrs[m.group(1).strip().lower()] = m.group(2).strip()
    clean = _ATTR_RE.sub("", without_tags)
    clean = re.sub(r"\s+", " ", clean).strip()

    if "max_load" in attrs:
        _parse_max_load_n(attrs["max_load"], file_id)
    if "dir" in attrs:
        _parse_dir_deg(attrs["dir"], file_id)

    return clean, tags, attrs


def load_notes(notes_path: str | Path) -> NotesDataset:
    """Parse a measurement series notes.txt file.

    Format:
    - Comment lines starting with '#' and blank lines are ignored anywhere.
    - Metadata section (before '--- measurements ---'): 'key: value' lines.
    - Measurements section (after '--- measurements ---'):
      '<file_id> <distance|cal|skip|bad|---|ref> [notes, [tags], key=value]'.
    """
    path = Path(notes_path)
    metadata: dict[str, str] = {}
    entries: list[NoteEntry] = []
    seen_file_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as fh:
        raw_lines = [line.strip() for line in fh]

    in_measurements = False
    for line_no, line in enumerate(raw_lines, start=1):
        if not line or line.startswith("#"):
            continue
        if _SECTION_RE.match(line):
            in_measurements = True
            continue

        if not in_measurements:
            if ":" not in line:
                raise ValueError(
                    f"Expected 'key: value' metadata or '--- measurements ---' "
                    f"on line {line_no} in {path}: {line!r}"
                )
            key_raw, val_raw = line.split(":", 1)
            key = re.sub(r"\s+", "_", key_raw.strip().lower())
            if not key:
                raise ValueError(f"Empty metadata key on line {line_no} in {path}: {line!r}")
            val = val_raw.strip()
            if val:
                if key in metadata:
                    raise ValueError(
                        f"Duplicate metadata key {key!r} on line {line_no} in {path}"
                    )
                metadata[key] = val
            continue

        parts = line.split(maxsplit=2)
        if len(parts) < 2:
            raise ValueError(f"Could not parse measurement line {line_no} in {path}: {line!r}")

        file_id, token = parts[0], parts[1]
        if file_id in seen_file_ids:
            raise ValueError(f"Duplicate file ID {file_id!r} on line {line_no} in {path}")
        seen_file_ids.add(file_id)

        raw_note = parts[2].strip() if len(parts) > 2 else ""
        note_text, tags, attrs = _parse_inline_note(raw_note, file_id)

        token_low = token.lower()
        if token_low in _PLACEHOLDER_TYPES:
            entries.append(
                NoteEntry(
                    file_id=file_id,
                    distance=None,
                    note=note_text,
                    kind=_PLACEHOLDER_TYPES[token_low],
                    tags=tags,
                    attrs=attrs,
                )
            )
        else:
            try:
                dist = float(token)
            except ValueError as exc:
                raise ValueError(
                    f"Could not parse distance/type {token!r} on line {line_no} in {path}: "
                    f"{line!r}{_comma_hint(token)}"
                ) from exc
            if not math.isfinite(dist) or dist <= 0:
                raise ValueError(
                    f"Invalid distance {token!r} on line {line_no} in {path}: "
                    f"must be a positive finite number (use 'skip' if the ball did not move)"
                )
            entries.append(
                NoteEntry(
                    file_id=file_id,
                    distance=dist,
                    note=note_text,
                    kind="kick",
                    tags=tags,
                    attrs=attrs,
                )
            )

    title = metadata.get("field", "")
    distance_unit = metadata.get("distance_unit")
    ball_mass_kg = _parse_mass_kg(metadata["ball_mass"]) if "ball_mass" in metadata else None
    ball_circumference_m = (
        _parse_length_m(metadata["ball_circumference"]) if "ball_circumference" in metadata else None
    )

    return NotesDataset(
        path=path,
        title=title,
        metadata=metadata,
        metadata_lines=[f"{k}: {v}" for k, v in metadata.items()],
        distance_unit=distance_unit,
        ball_mass_kg=ball_mass_kg,
        ball_circumference_m=ball_circumference_m,
        entries=entries,
    )


def find_notes_file(
    series_or_path: str | Path,
    recordings_root: Path = DEFAULT_RECORDINGS_ROOT,
) -> tuple[str, Path, Path]:
    """Resolve a series name, series directory, or explicit notes file path.

    Returns (series_name, notes_file_path, recordings_dir).
    """
    p = Path(series_or_path)
    if p.is_file():
        return (p.parent.name, p, p.parent)

    for folder in (p, recordings_root / p):
        if folder.is_dir():
            notes_file = folder / "notes.txt"
            if notes_file.is_file():
                return (folder.name, notes_file, folder)
            raise FileNotFoundError(f"No notes.txt found inside {folder}")

    raise FileNotFoundError(
        f"Could not find notes file or series folder for {series_or_path!r} "
        f"(checked {p} and {recordings_root / p})."
    )


def discover_series(recordings_root: Path = DEFAULT_RECORDINGS_ROOT) -> list[tuple[str, Path, Path]]:
    """Discover all measurement series folders under recordings_root containing notes.txt."""
    if not recordings_root.is_dir():
        return []
    found: list[tuple[str, Path, Path]] = []
    for child in sorted(recordings_root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        notes_file = child / "notes.txt"
        if notes_file.is_file():
            found.append((child.name, notes_file, child))
    return found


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
