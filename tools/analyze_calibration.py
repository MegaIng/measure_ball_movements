"""Fit and verify load-cell gravity/inertia compensation from air-swing / orientation recordings."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from tools.mfad_io import (
    find_notes_file,
    load_notes,
    load_recording,
    resolve_recording_path,
)


def _fit_linear(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares fit y ~ X @ coef. Returns (coef, r2, rmse)."""
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ coef
    resid = y - pred
    rmse = float(np.sqrt(np.mean(resid**2)))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else float("nan")
    return coef, r2, rmse


def run_calibration(
    cal_specs: list[tuple[Path, float | None]],
    check_notes_path: Path | None = None,
    recordings_dir: Path | None = None,
    impact_margin_ms: float = 50.0,
    out_path: Path | None = None,
) -> tuple[float, float, float, float]:
    """Fit load = c0 + m_x * ax across calibration files (each with an optional |load| cap).

    Returns (c0, m_x, r2, rmse).
    """
    loaded = []
    all_ax: list[np.ndarray] = []
    all_ay: list[np.ndarray] = []
    all_az: list[np.ndarray] = []
    all_y: list[np.ndarray] = []

    for csv_path, max_load_n in cal_specs:
        rec = load_recording(csv_path)
        if rec.load_n.size == 0 or rec.imu_t_s.size == 0:
            print(f"Skipping {csv_path}: empty load or IMU stream.")
            continue

        load_at_imu = np.interp(rec.imu_t_s, rec.load_t_s, rec.load_n)
        if max_load_n is not None:
            mask = np.abs(load_at_imu) <= max_load_n
        else:
            mask = np.ones_like(load_at_imu, dtype=bool)

        ax_m = rec.accel_x[mask]
        ay_m = rec.accel_y[mask]
        az_m = rec.accel_z[mask]
        y_m = load_at_imu[mask]

        c1, r2_1, rmse_1 = _fit_linear(np.column_stack([np.ones(ax_m.size), ax_m]), y_m)
        c3, r2_3, rmse_3 = _fit_linear(
            np.column_stack([np.ones(ax_m.size), ax_m, ay_m, az_m]), y_m
        )

        excluded_n = int(load_at_imu.size - ax_m.size)
        excl_str = f" (excluded {excluded_n} pts with |load| > {max_load_n:g} N)" if excluded_n else ""
        print(f"=== {csv_path.name} (n={ax_m.size}{excl_str}) ===")
        print(
            f"  1-axis (ax):       c0 = {c1[0]:+.4f} N, m_x = {c1[1]:+.4f} kg "
            f"(head mass ~ {-c1[1]*1000:.1f} g) | R^2 = {r2_1:.4f}, RMSE = {rmse_1:.4f} N"
        )
        print(
            f"  3-axis (ax,ay,az): c0 = {c3[0]:+.4f} N, "
            f"m = ({c3[1]:+.4f}, {c3[2]:+.4f}, {c3[3]:+.4f}) kg | "
            f"R^2 = {r2_3:.4f}, RMSE = {rmse_3:.4f} N"
        )

        loaded.append((rec, load_at_imu, mask, c1, max_load_n))
        all_ax.append(ax_m)
        all_ay.append(ay_m)
        all_az.append(az_m)
        all_y.append(y_m)

    if not loaded:
        raise SystemExit("No usable calibration recordings loaded.")

    comb_ax = np.concatenate(all_ax)
    comb_ay = np.concatenate(all_ay)
    comb_az = np.concatenate(all_az)
    comb_y = np.concatenate(all_y)

    c1_all, r2_1_all, rmse_1_all = _fit_linear(
        np.column_stack([np.ones(comb_ax.size), comb_ax]), comb_y
    )
    c3_all, r2_3_all, rmse_3_all = _fit_linear(
        np.column_stack([np.ones(comb_ax.size), comb_ax, comb_ay, comb_az]), comb_y
    )

    if len(loaded) > 1:
        print(f"\n=== Combined ({len(loaded)} files, n={comb_ax.size}) ===")
        print(
            f"  1-axis (ax):       c0 = {c1_all[0]:+.4f} N, m_x = {c1_all[1]:+.4f} kg "
            f"(head mass ~ {-c1_all[1]*1000:.1f} g) | R^2 = {r2_1_all:.4f}, RMSE = {rmse_1_all:.4f} N"
        )
        print(
            f"  3-axis (ax,ay,az): c0 = {c3_all[0]:+.4f} N, "
            f"m = ({c3_all[1]:+.4f}, {c3_all[2]:+.4f}, {c3_all[3]:+.4f}) kg | "
            f"R^2 = {r2_3_all:.4f}, RMSE = {rmse_3_all:.4f} N"
        )

    if check_notes_path is not None:
        notes = load_notes(check_notes_path)
        rec_dir = recordings_dir or check_notes_path.parent
        margin_s = impact_margin_ms / 1e3
        print(
            f"\nNon-impact residual check using combined 1-axis fit "
            f"(|t - t_peak| > {impact_margin_ms:g} ms):"
        )
        print(
            f"  {'id':<4} {'raw_mean':>9} {'raw_rmse':>9} {'cor_mean':>9} {'cor_rmse':>9}  note"
        )
        for entry in notes.kick_entries():
            r = load_recording(resolve_recording_path(rec_dir, entry.file_id))
            li = np.interp(r.imu_t_s, r.load_t_s, r.load_n)
            tp = float(r.load_t_s[int(np.argmax(r.load_n))])
            m = np.abs(r.imu_t_s - tp) > margin_s
            raw_seg = li[m]
            cor_seg = raw_seg - (c1_all[0] + c1_all[1] * r.accel_x[m])
            print(
                f"  {entry.file_id:<4} "
                f"{float(np.mean(raw_seg)):+9.3f} "
                f"{float(np.sqrt(np.mean(raw_seg**2))):9.3f} "
                f"{float(np.mean(cor_seg)):+9.3f} "
                f"{float(np.sqrt(np.mean(cor_seg**2))):9.3f}  "
                f"{entry.note}"
            )

    if out_path is not None:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_files = len(loaded)
        fig, axes = plt.subplots(
            n_files, 2, figsize=(13, 3.8 * n_files), constrained_layout=True, squeeze=False
        )
        fig.suptitle(
            f"Gravity & inertia calibration: load = {c1_all[0]:+.3f} + ({c1_all[1]:+.4f}) * ax "
            f"(m_head ~ {-c1_all[1]*1000:.1f} g, R^2={r2_1_all:.4f}, RMSE={rmse_1_all:.3f} N)",
            fontsize=11,
        )

        for row_idx, (rec, load_at_imu, mask, c1, cap) in enumerate(loaded):
            ax_scat = axes[row_idx, 0]
            ax_time = axes[row_idx, 1]

            if np.any(~mask):
                ax_scat.scatter(
                    rec.accel_x[~mask],
                    load_at_imu[~mask],
                    s=4,
                    alpha=0.25,
                    color="tab:red",
                    label=f"excluded (|load|>{cap:g}N)",
                )
            ax_scat.scatter(
                rec.accel_x[mask],
                load_at_imu[mask],
                s=4,
                alpha=0.35,
                color="tab:blue",
                label="included samples",
            )
            x_line = np.linspace(float(np.min(rec.accel_x[mask])), float(np.max(rec.accel_x[mask])), 100)
            ax_scat.plot(
                x_line,
                c1[0] + c1[1] * x_line,
                color="black",
                lw=1.5,
                label=f"fit: {c1[0]:+.2f} {c1[1]:+.3f}*ax",
            )
            ax_scat.set_title(f"{rec.path.name}: load vs accel_X")
            ax_scat.set_xlabel("accel_X (m/s^2)")
            ax_scat.set_ylabel("load (N)")
            ax_scat.legend(loc="best", fontsize=8)
            ax_scat.grid(True, alpha=0.3)

            resid = load_at_imu - (c1_all[0] + c1_all[1] * rec.accel_x)
            ax_time.plot(rec.imu_t_s, load_at_imu, lw=0.8, alpha=0.6, color="tab:green", label="raw load")
            ax_time.plot(rec.imu_t_s, resid, lw=0.8, color="tab:purple", label="residual (load - model)")
            ax_time.axhline(0.0, color="gray", ls="--", lw=0.8)
            ax_time.set_title(f"{rec.path.name}: raw vs gravity/inertia-compensated load")
            ax_time.set_xlabel("time (s)")
            ax_time.set_ylabel("force (N)")
            ax_time.legend(loc="best", fontsize=8)
            ax_time.grid(True, alpha=0.3)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"\nSaved calibration plot to {out_path}")

    return float(c1_all[0]), float(c1_all[1]), r2_1_all, rmse_1_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fit load_N = c0 + m_x * accel_x on free-motion / static orientation recordings. "
            "Pass explicit .csv files OR --series <name_or_notes.txt> to auto-load 'cal' entries."
        )
    )
    parser.add_argument(
        "csv_files",
        nargs="*",
        type=Path,
        help="Optional explicit MFAD .csv calibration recordings.",
    )
    parser.add_argument(
        "--series",
        type=str,
        default=None,
        help="Series name, folder, or notes.txt to auto-discover 'cal' recordings and check residuals.",
    )
    parser.add_argument(
        "--max-load",
        type=float,
        default=None,
        help="Optional |load| cap (N) override applied to all calibration files.",
    )
    parser.add_argument(
        "--check-notes",
        type=Path,
        default=None,
        help="Optional notes .txt file to verify non-impact residuals across kick recordings.",
    )
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=None,
        help="Directory for --check-notes CSVs (default: parent directory of --check-notes).",
    )
    parser.add_argument(
        "--impact-margin-ms",
        type=float,
        default=50.0,
        help="Exclusion half-window (ms) around peak load when checking non-impact residuals (default: 50).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output plot path (PNG/SVG).",
    )
    args = parser.parse_args()

    cal_specs: list[tuple[Path, float | None]] = []
    check_notes = args.check_notes
    rec_dir = args.recordings_dir

    if args.series is not None:
        _, notes_path, series_dir = find_notes_file(args.series)
        notes = load_notes(notes_path)
        for entry in notes.calibration_entries():
            cap = args.max_load if args.max_load is not None else entry.max_load_n
            cal_specs.append((resolve_recording_path(series_dir, entry.file_id), cap))
        if check_notes is None:
            check_notes = notes_path
            rec_dir = series_dir

    for p in args.csv_files:
        cal_specs.append((p, args.max_load))

    if not cal_specs:
        raise SystemExit("Provide one or more .csv files or --series <name_or_notes.txt> with 'cal' entries.")

    run_calibration(
        cal_specs=cal_specs,
        check_notes_path=check_notes,
        recordings_dir=rec_dir,
        impact_margin_ms=args.impact_margin_ms,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
