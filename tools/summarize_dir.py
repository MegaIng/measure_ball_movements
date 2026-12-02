"""Summarize all MFAD CSV recordings in a directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tools.mfad_io import DEFAULT_RECORDINGS_ROOT, extract_main_pulse, load_recording


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List basic quality and signal metrics for all .csv recordings in a series or directory."
    )
    parser.add_argument(
        "recordings_dir",
        type=Path,
        help="Series name (under recordings/) or directory containing MFAD .csv recordings.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Force threshold (N) used to bound the main positive pulse (default: 0.0).",
    )
    args = parser.parse_args()

    target_dir = args.recordings_dir
    if not target_dir.is_dir() and (DEFAULT_RECORDINGS_ROOT / target_dir).is_dir():
        target_dir = DEFAULT_RECORDINGS_ROOT / target_dir

    csv_files = sorted(target_dir.glob("*.csv"))
    if not csv_files:
        raise SystemExit(f"No .csv files found in {target_dir}")

    header = (
        f"{'file':<6} {'dur_s':>7} {'load_Hz':>8} {'imu_Hz':>7} {'bad_dt':>6} "
        f"{'min_N':>8} {'med_N':>7} {'max_N':>8} {'pulse_ms':>9} {'imp_Ns':>8}  mark"
    )
    print(header)
    print("-" * len(header) + "----------------")

    for csv_path in csv_files:
        rec = load_recording(csv_path)
        if rec.load_n.size == 0:
            print(f"{rec.file_id:<6}   (empty / no load-cell samples)")
            continue
        pulse = extract_main_pulse(rec, threshold_n=args.threshold)
        bad_dt = rec.load_timing.non_monotonic_count + rec.imu_timing.non_monotonic_count
        print(
            f"{rec.file_id:<6} "
            f"{rec.duration_s:7.2f} "
            f"{rec.load_timing.sample_rate_hz:8.1f} "
            f"{rec.imu_timing.sample_rate_hz:7.1f} "
            f"{bad_dt:6d} "
            f"{float(np.min(rec.load_n)):8.2f} "
            f"{float(np.median(rec.load_n)):7.2f} "
            f"{pulse.peak_load_n:8.2f} "
            f"{pulse.duration_ms:9.2f} "
            f"{pulse.impulse_ns:8.4f}  "
            f"{rec.mark}"
        )


if __name__ == "__main__":
    main()
