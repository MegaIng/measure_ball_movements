"""Inspect and plot a single MFAD CSV recording (full timeline + zoom around peak)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from tools.mfad_io import extract_main_pulse, load_recording


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect metadata, timing, and load/IMU waveforms for one MFAD .csv recording."
    )
    parser.add_argument("csv_path", type=Path, help="Path to an MFAD .csv recording.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Force threshold (N) to bound the main positive pulse (default: 0.0).",
    )
    parser.add_argument(
        "--zoom-ms",
        type=float,
        default=100.0,
        help="Half-width (ms) around the peak for the zoomed panel (default: 100.0).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output image path (e.g. plot.png). If omitted, opens an interactive window.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Also show the interactive plot window when --out is given.",
    )
    args = parser.parse_args()

    if args.out is not None and not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rec = load_recording(args.csv_path)
    pulse = extract_main_pulse(rec, threshold_n=args.threshold)

    print(f"File:             {rec.path}")
    print(f"Mark:             {rec.mark}")
    print(f"Calibration:      {' | '.join(rec.calibration_lines)}")
    print(f"Duration:         {rec.duration_s:.3f} s")
    print(
        f"Load stream:      {rec.load_timing.count} samples, "
        f"{rec.load_timing.sample_rate_hz:.1f} Hz "
        f"(dt={rec.load_timing.dt_mean_ms:.3f} +/- {rec.load_timing.dt_std_ms:.3f} ms, "
        f"range [{rec.load_timing.dt_min_ms:.3f}, {rec.load_timing.dt_max_ms:.3f}] ms, "
        f"non-monotonic={rec.load_timing.non_monotonic_count})"
    )
    print(
        f"IMU stream:       {rec.imu_timing.count} samples, "
        f"{rec.imu_timing.sample_rate_hz:.1f} Hz "
        f"(dt={rec.imu_timing.dt_mean_ms:.3f} +/- {rec.imu_timing.dt_std_ms:.3f} ms, "
        f"range [{rec.imu_timing.dt_min_ms:.3f}, {rec.imu_timing.dt_max_ms:.3f}] ms, "
        f"non-monotonic={rec.imu_timing.non_monotonic_count})"
    )
    print(
        f"Load stats (N):   min={float(np.min(rec.load_n)):.2f}, "
        f"median={float(np.median(rec.load_n)):.2f}, max={pulse.peak_load_n:.2f}"
    )
    print(
        f"Main pulse (> {pulse.threshold_n:.2f} N): "
        f"t=[{pulse.start_time_s:.4f}, {pulse.end_time_s:.4f}] s "
        f"(dur={pulse.duration_ms:.2f} ms, {pulse.sample_count} samples), "
        f"peak={pulse.peak_load_n:.2f} N @ {pulse.peak_time_s:.4f} s, "
        f"impulse={pulse.impulse_ns:.4f} N*s"
    )

    accel_mag = np.sqrt(rec.accel_x**2 + rec.accel_y**2 + rec.accel_z**2)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    fig.suptitle(
        f"{rec.path.name} ({rec.mark}) | peak={pulse.peak_load_n:.2f} N, "
        f"impulse={pulse.impulse_ns:.4f} N*s, dur={pulse.duration_ms:.1f} ms"
    )

    # Full load
    ax = axes[0, 0]
    ax.plot(rec.load_t_s, rec.load_n, lw=0.8, color="tab:green")
    ax.axhline(args.threshold, color="gray", ls="--", lw=0.8)
    ax.axvspan(pulse.start_time_s, pulse.end_time_s, color="tab:purple", alpha=0.2)
    ax.set_title("Load cell (full)")
    ax.set_ylabel("load (N)")
    ax.grid(True, alpha=0.3)

    # Full IMU
    ax = axes[1, 0]
    ax.plot(rec.imu_t_s, rec.accel_x, lw=0.7, label="ax")
    ax.plot(rec.imu_t_s, rec.accel_y, lw=0.7, label="ay")
    ax.plot(rec.imu_t_s, rec.accel_z, lw=0.7, label="az")
    ax.plot(rec.imu_t_s, accel_mag, lw=0.8, color="black", alpha=0.6, label="|a|")
    ax.axvspan(pulse.start_time_s, pulse.end_time_s, color="tab:purple", alpha=0.2)
    ax.set_title("IMU acceleration (full, raw sensor axes)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("acceleration (m/s^2)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Zoomed load
    z_half = args.zoom_ms / 1e3
    t_lo = pulse.peak_time_s - z_half
    t_hi = pulse.peak_time_s + z_half
    l_mask = (rec.load_t_s >= t_lo) & (rec.load_t_s <= t_hi)
    i_mask = (rec.imu_t_s >= t_lo) & (rec.imu_t_s <= t_hi)

    ax = axes[0, 1]
    t_rel_l = (rec.load_t_s[l_mask] - pulse.peak_time_s) * 1e3
    ax.plot(t_rel_l, rec.load_n[l_mask], "-o", ms=2.5, lw=1.0, color="tab:green")
    ax.axhline(args.threshold, color="gray", ls="--", lw=0.8)
    ax.axvspan(
        (pulse.start_time_s - pulse.peak_time_s) * 1e3,
        (pulse.end_time_s - pulse.peak_time_s) * 1e3,
        color="tab:purple",
        alpha=0.2,
        label=f"pulse ({pulse.duration_ms:.1f} ms)",
    )
    ax.set_title(f"Load cell (zoom +/-{args.zoom_ms:.0f} ms around peak)")
    ax.set_ylabel("load (N)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Zoomed IMU
    ax = axes[1, 1]
    t_rel_i = (rec.imu_t_s[i_mask] - pulse.peak_time_s) * 1e3
    ax.plot(t_rel_i, rec.accel_x[i_mask], "-o", ms=2.0, lw=0.9, label="ax")
    ax.plot(t_rel_i, rec.accel_y[i_mask], "-o", ms=2.0, lw=0.9, label="ay")
    ax.plot(t_rel_i, rec.accel_z[i_mask], "-o", ms=2.0, lw=0.9, label="az")
    ax.plot(t_rel_i, accel_mag[i_mask], lw=1.0, color="black", alpha=0.6, label="|a|")
    ax.axvspan(
        (pulse.start_time_s - pulse.peak_time_s) * 1e3,
        (pulse.end_time_s - pulse.peak_time_s) * 1e3,
        color="tab:purple",
        alpha=0.2,
    )
    ax.set_title(f"IMU acceleration (zoom +/-{args.zoom_ms:.0f} ms around peak)")
    ax.set_xlabel("time relative to peak (ms)")
    ax.set_ylabel("acceleration (m/s^2)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=150)
        print(f"Saved plot to {args.out}")
    if args.show or args.out is None:
        plt.show()


if __name__ == "__main__":
    main()
