"""Basic analysis linking manual distance notes to MFAD kick recordings."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

from tools.mfad_io import (
    NoteEntry,
    PulseSummary,
    Recording,
    extract_main_pulse,
    find_notes_file,
    load_notes,
    load_recording,
    resolve_recording_path,
)


@dataclass
class AnalyzedSample:
    entry: NoteEntry
    recording: Recording
    pulse: PulseSummary
    load_min_n: float
    load_median_n: float
    imu_peak_mag_ms2: float
    implied_v0_ms: float | None = None
    implied_decel_ms2: float | None = None
    implied_mu_eff: float | None = None


def _corr_summary(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Return (pearson_r, pearson_p, spearman_rho, spearman_p)."""
    if x.size < 3:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    pr = stats.pearsonr(x, y)
    sr = stats.spearmanr(x, y)
    return (
        float(pr.statistic),
        float(pr.pvalue),
        float(sr.statistic),
        float(sr.pvalue),
    )


def _plot_waveforms(
    samples: list[AnalyzedSample],
    title: str,
    distance_unit: str | None,
    zoom_ms: float | None,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    n = len(samples)
    cols = min(2, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 3.0 * rows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()

    mode_label = f"zoom +/-{zoom_ms:.0f} ms around peak" if zoom_ms is not None else "full duration"
    fig.suptitle(f"{title} — Load cell waveforms ({mode_label})", fontsize=12)
    unit_suffix = f" {distance_unit}" if distance_unit else ""

    for ax, sample in zip(axes_flat, samples):
        rec = sample.recording
        pulse = sample.pulse
        if zoom_ms is not None:
            half_s = zoom_ms / 1e3
            mask = (rec.load_t_s >= pulse.peak_time_s - half_s) & (
                rec.load_t_s <= pulse.peak_time_s + half_s
            )
            x_vals = (rec.load_t_s[mask] - pulse.peak_time_s) * 1e3
            y_vals = rec.load_n[mask]
            s_x = (pulse.start_time_s - pulse.peak_time_s) * 1e3
            e_x = (pulse.end_time_s - pulse.peak_time_s) * 1e3
            ax.plot(x_vals, y_vals, "-o", ms=2.0, lw=1.0, color="tab:green")
            ax.set_xlabel("t - t_peak (ms)")
        else:
            ax.plot(rec.load_t_s, rec.load_n, lw=0.8, color="tab:green")
            s_x = pulse.start_time_s
            e_x = pulse.end_time_s
            ax.set_xlabel("time (s)")

        ax.axhline(pulse.threshold_n, color="gray", ls="--", lw=0.8)
        ax.axvspan(s_x, e_x, color="tab:purple", alpha=0.2)
        tag_str = " " + " ".join(f"[{t}]" for t in sample.entry.tags) if sample.entry.tags else ""
        note_str = f" {sample.entry.note}" if sample.entry.note else ""
        ax.set_title(
            f"{sample.entry.file_id}: dist={sample.entry.distance:g}{unit_suffix} | "
            f"pk={pulse.peak_load_n:.1f} N, J={pulse.impulse_ns:.3f} N*s, "
            f"dur={pulse.duration_ms:.1f} ms{tag_str}{note_str}",
            fontsize=8.5,
        )
        ax.set_ylabel("load (N)")
        ax.grid(True, alpha=0.3)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_strength_vs_distance(
    samples: list[AnalyzedSample],
    title: str,
    distance_label: str,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    distances = np.array([s.entry.distance for s in samples], dtype=np.float64)
    peaks = np.array([s.pulse.peak_load_n for s in samples], dtype=np.float64)
    impulses = np.array([s.pulse.impulse_ns for s in samples], dtype=np.float64)
    impulses_sq = impulses**2
    has_reverse = any(s.entry.is_reverse for s in samples)

    panels = [
        ("Peak load (N)", peaks, False),
        ("Pulse impulse J (N*s)", impulses, False),
        ("Squared impulse J^2 ((N*s)^2)", impulses_sq, True),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    fig.suptitle(f"{title} — Kick strength metrics vs distance (n={len(samples)})", fontsize=12)

    for ax, (xlabel, xvals, show_origin_fit) in zip(axes, panels):
        pr, pp, sr, sp = _corr_summary(xvals, distances)
        for sample, xv, yv in zip(samples, xvals, distances):
            has_note = bool(sample.entry.note)
            marker = "^" if sample.entry.is_reverse else "o"
            ax.scatter(
                xv,
                yv,
                s=60,
                marker=marker,
                facecolors="none" if has_note else "tab:blue",
                edgecolors="tab:orange" if has_note else "tab:blue",
                linewidths=1.5,
                zorder=3,
            )
            ax.annotate(
                sample.entry.file_id,
                (xv, yv),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8.5,
            )

        if xvals.size >= 2:
            x_line = np.linspace(0.0, float(np.max(xvals)) * 1.05, 100)
            slope, intercept = np.polyfit(xvals, distances, 1)
            ax.plot(
                x_line,
                slope * x_line + intercept,
                ls="--",
                lw=1.0,
                color="gray",
                alpha=0.7,
                label=f"linear fit (r={pr:.3f})",
            )
            if show_origin_fit:
                k = float(np.dot(xvals, distances) / np.dot(xvals, xvals))
                y_pred = k * xvals
                ss_res = float(np.sum((distances - y_pred) ** 2))
                ss_tot = float(np.sum((distances - np.mean(distances)) ** 2))
                r2_0 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
                ax.plot(
                    x_line,
                    k * x_line,
                    ls="-",
                    lw=1.2,
                    color="tab:purple",
                    alpha=0.8,
                    label=f"d = {k:.1f} * J^2 (R^2={r2_0:.3f})",
                )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(distance_label)
        ax.set_title(
            f"Pearson r={pr:.3f} (p={pp:.3g})\nSpearman rho={sr:.3f} (p={sp:.3g})",
            fontsize=9.5,
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    axes[0].scatter([], [], s=55, facecolors="tab:blue", edgecolors="tab:blue", label="no note in txt")
    axes[0].scatter(
        [], [], s=55, facecolors="none", edgecolors="tab:orange", linewidths=1.5, label="has note in txt"
    )
    if has_reverse:
        axes[0].scatter(
            [], [], s=55, marker="^", facecolors="tab:blue", edgecolors="tab:blue", label="[reverse] kick"
        )
    axes[0].legend(loc="best", fontsize=8)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_analyze(
    series_or_notes: str | Path,
    recordings_dir: Path | None = None,
    threshold_n: float = 0.0,
    exclude: list[str] | None = None,
    include_excluded: bool = False,
    distance_unit_override: str | None = None,
    zoom_ms: float = 50.0,
    out_dir: Path | None = None,
) -> list[AnalyzedSample]:
    """Run basic summary, correlations, and waveform/scatter plots for a notes file or series."""
    series_name, notes_path, default_rec_dir = find_notes_file(series_or_notes)
    rec_dir = recordings_dir or default_rec_dir
    notes = load_notes(notes_path)
    excluded_ids = set(exclude or [])
    distance_unit = distance_unit_override if distance_unit_override is not None else notes.distance_unit
    has_kinematics = (
        notes.ball_mass_kg is not None
        and notes.ball_mass_kg > 0
        and (distance_unit or "").lower() == "m"
    )

    samples: list[AnalyzedSample] = []
    cal_entries: list[NoteEntry] = []
    skipped_entries: list[NoteEntry] = []
    other_entries: list[NoteEntry] = []

    for entry in notes.entries:
        if entry.is_calibration:
            cal_entries.append(entry)
            continue
        if entry.distance is None:
            if entry.is_excluded:
                skipped_entries.append(entry)
            else:
                other_entries.append(entry)
            continue
        if entry.file_id in excluded_ids or (entry.is_excluded and not include_excluded):
            skipped_entries.append(entry)
            continue

        csv_path = resolve_recording_path(rec_dir, entry.file_id)
        rec = load_recording(csv_path)
        pulse = extract_main_pulse(rec, threshold_n=threshold_n)

        half_s = zoom_ms / 1e3
        imu_mask = (rec.imu_t_s >= pulse.peak_time_s - half_s) & (
            rec.imu_t_s <= pulse.peak_time_s + half_s
        )
        if np.any(imu_mask):
            imu_mag = np.sqrt(
                rec.accel_x[imu_mask] ** 2
                + rec.accel_y[imu_mask] ** 2
                + rec.accel_z[imu_mask] ** 2
            )
            imu_peak = float(np.max(imu_mag))
        else:
            imu_peak = float("nan")

        v0: float | None = None
        a_eff: float | None = None
        mu_eff: float | None = None
        if has_kinematics and notes.ball_mass_kg is not None:
            v0 = pulse.impulse_ns / notes.ball_mass_kg
            if entry.distance > 0:
                a_eff = (v0**2) / (2.0 * entry.distance)
                if rec.gravity_ms2 is not None and rec.gravity_ms2 > 0:
                    mu_eff = a_eff / rec.gravity_ms2

        samples.append(
            AnalyzedSample(
                entry=entry,
                recording=rec,
                pulse=pulse,
                load_min_n=float(np.min(rec.load_n)),
                load_median_n=float(np.median(rec.load_n)),
                imu_peak_mag_ms2=imu_peak,
                implied_v0_ms=v0,
                implied_decel_ms2=a_eff,
                implied_mu_eff=mu_eff,
            )
        )

    if not samples:
        raise SystemExit(f"No distance-labeled kicks to analyze in {notes_path}.")

    title = notes.title or series_name
    print(f"Dataset:   {title}")
    print(f"Notes:     {notes_path}")
    if notes.metadata_lines:
        print(f"Metadata:  {' | '.join(notes.metadata_lines)}")
    if distance_unit:
        print(f"Dist unit: {distance_unit}")
    if notes.ball_mass_kg is not None:
        print(f"Ball mass: {notes.ball_mass_kg * 1000:.1f} g ({notes.ball_mass_kg:.4f} kg)")
    if notes.ball_circumference_m is not None:
        radius_m = notes.ball_circumference_m / (2.0 * math.pi)
        print(
            f"Ball circ: {notes.ball_circumference_m * 100:.1f} cm "
            f"(radius={radius_m * 100:.2f} cm)"
        )
    print(f"Threshold: {threshold_n:.2f} N")
    if cal_entries:
        cal_s = ", ".join(f"{e.file_id} ({e.note})" if e.note else e.file_id for e in cal_entries)
        print(f"Cal runs:  {cal_s}")
    if skipped_entries:
        sk_s = ", ".join(e.file_id for e in skipped_entries)
        print(f"Excluded:  {sk_s}")
    if other_entries:
        oth_s = ", ".join(e.file_id for e in other_entries)
        print(f"Ref runs:  {oth_s}")
    print()

    header = (
        f"{'id':<4} {'dist':>6} {'dur_s':>6} {'med_N':>7} {'min_N':>7} "
        f"{'pk_N':>7} {'p_ms':>6} {'p_pts':>5} {'imp_Ns':>8} {'imu|a|':>7}"
        + (f" {'v0_m/s':>7} {'a_eff':>6} {'mu_eff':>6}" if has_kinematics else "")
        + f"  {'mark':<18} note"
    )
    print(header)
    print("-" * (len(header) + 12))
    for s in samples:
        kin_cols = ""
        if has_kinematics:
            v0_s = f"{s.implied_v0_ms:7.2f}" if s.implied_v0_ms is not None else f"{'nan':>7}"
            ae_s = f"{s.implied_decel_ms2:6.2f}" if s.implied_decel_ms2 is not None else f"{'nan':>6}"
            mu_s = f"{s.implied_mu_eff:6.3f}" if s.implied_mu_eff is not None else f"{'nan':>6}"
            kin_cols = f" {v0_s} {ae_s} {mu_s}"
        tag_prefix = " ".join(f"[{t}]" for t in s.entry.tags)
        note_disp = f"{tag_prefix} {s.entry.note}".strip()
        print(
            f"{s.entry.file_id:<4} "
            f"{s.entry.distance:6.2f} "
            f"{s.recording.duration_s:6.2f} "
            f"{s.load_median_n:7.2f} "
            f"{s.load_min_n:7.2f} "
            f"{s.pulse.peak_load_n:7.2f} "
            f"{s.pulse.duration_ms:6.2f} "
            f"{s.pulse.sample_count:5d} "
            f"{s.pulse.impulse_ns:8.4f} "
            f"{s.imu_peak_mag_ms2:7.1f}"
            f"{kin_cols}  "
            f"{s.recording.mark:<18} "
            f"{note_disp}"
        )

    distances = np.array([s.entry.distance for s in samples], dtype=np.float64)
    peaks = np.array([s.pulse.peak_load_n for s in samples], dtype=np.float64)
    impulses = np.array([s.pulse.impulse_ns for s in samples], dtype=np.float64)

    print(f"\nCorrelations with distance (n={len(samples)}):")
    for label, vals in [
        ("peak_load_N", peaks),
        ("impulse_Ns", impulses),
        ("impulse_Ns^2", impulses**2),
    ]:
        pr, pp, sr, sp = _corr_summary(vals, distances)
        print(
            f"  {label:<14}: Pearson r = {pr:+.4f} (p = {pp:.4g}), "
            f"Spearman rho = {sr:+.4f} (p = {sp:.4g})"
        )

    if impulses.size >= 2:
        j2 = impulses**2
        k = float(np.dot(j2, distances) / np.dot(j2, j2))
        y_pred = k * j2
        ss_res = float(np.sum((distances - y_pred) ** 2))
        ss_tot = float(np.sum((distances - np.mean(distances)) ** 2))
        r2_0 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        print(f"\nSimple zero-intercept quadratic fit: d = {k:.2f} * J^2 (R^2 = {r2_0:.4f})")
        if has_kinematics and notes.ball_mass_kg is not None and k > 0:
            a_fit = 1.0 / (2.0 * (notes.ball_mass_kg**2) * k)
            g_vals = [s.recording.gravity_ms2 for s in samples if s.recording.gravity_ms2]
            if g_vals:
                g_mean = float(np.mean(g_vals))
                print(
                    f"  => implied effective deceleration a_eff = {a_fit:.3f} m/s^2 "
                    f"(mu_eff = {a_fit / g_mean:.4f} at g = {g_mean:.3f} m/s^2)"
                )
            else:
                print(f"  => implied effective deceleration a_eff = {a_fit:.3f} m/s^2")

    if out_dir is not None:
        matplotlib.use("Agg")
        out_dir.mkdir(parents=True, exist_ok=True)

        csv_out = out_dir / "summary.csv"
        with csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "file_id",
                    "distance",
                    "distance_unit",
                    "direction_deg",
                    "is_reverse",
                    "tags",
                    "duration_s",
                    "load_fs_hz",
                    "imu_fs_hz",
                    "non_monotonic_dt",
                    "load_median_N",
                    "load_min_N",
                    "peak_load_N",
                    "peak_time_s",
                    "pulse_duration_ms",
                    "pulse_samples",
                    "impulse_Ns",
                    "imu_peak_mag_ms2",
                    "implied_v0_ms",
                    "implied_decel_ms2",
                    "implied_mu_eff",
                    "mark",
                    "note",
                ]
            )
            for s in samples:
                bad_dt = (
                    s.recording.load_timing.non_monotonic_count
                    + s.recording.imu_timing.non_monotonic_count
                )
                writer.writerow(
                    [
                        s.entry.file_id,
                        s.entry.distance,
                        distance_unit or "",
                        f"{s.entry.direction_deg:g}" if s.entry.direction_deg is not None else "",
                        "1" if s.entry.is_reverse else "0",
                        ",".join(s.entry.tags),
                        f"{s.recording.duration_s:.6f}",
                        f"{s.recording.load_timing.sample_rate_hz:.2f}",
                        f"{s.recording.imu_timing.sample_rate_hz:.2f}",
                        bad_dt,
                        f"{s.load_median_n:.4f}",
                        f"{s.load_min_n:.4f}",
                        f"{s.pulse.peak_load_n:.4f}",
                        f"{s.pulse.peak_time_s:.6f}",
                        f"{s.pulse.duration_ms:.3f}",
                        s.pulse.sample_count,
                        f"{s.pulse.impulse_ns:.6f}",
                        f"{s.imu_peak_mag_ms2:.3f}",
                        f"{s.implied_v0_ms:.4f}" if s.implied_v0_ms is not None else "",
                        f"{s.implied_decel_ms2:.4f}" if s.implied_decel_ms2 is not None else "",
                        f"{s.implied_mu_eff:.5f}" if s.implied_mu_eff is not None else "",
                        s.recording.mark,
                        s.entry.note,
                    ]
                )

        dist_label = f"distance ({distance_unit})" if distance_unit else "distance (from notes)"
        _plot_waveforms(
            samples,
            title,
            distance_unit=distance_unit,
            zoom_ms=zoom_ms,
            out_path=out_dir / "waveforms_zoomed.png",
        )
        _plot_waveforms(
            samples,
            title,
            distance_unit=distance_unit,
            zoom_ms=None,
            out_path=out_dir / "waveforms_full.png",
        )
        _plot_strength_vs_distance(
            samples,
            title,
            distance_label=dist_label,
            out_path=out_dir / "strength_vs_distance.png",
        )
        print(f"\nWrote summary.csv and diagnostic plots to {out_dir}")

    return samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze MFAD recordings listed in a series folder or manual notes file."
    )
    parser.add_argument(
        "series_or_notes",
        type=str,
        help="Series name (under recordings/), series directory, or path to notes.txt.",
    )
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=None,
        help="Directory containing .csv recordings (default: parent directory of notes file).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Force threshold (N) to bound the main positive pulse (default: 0.0).",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="Additional recording IDs to exclude.",
    )
    parser.add_argument(
        "--include-excluded",
        action="store_true",
        help="Include entries tagged [exclude] in the notes file.",
    )
    parser.add_argument(
        "--distance-unit",
        type=str,
        default=None,
        help="Optional distance unit override (defaults to unit parsed from notes).",
    )
    parser.add_argument(
        "--zoom-ms",
        type=float,
        default=50.0,
        help="Half-width (ms) around peak for zoomed waveform grid (default: 50.0).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write summary.csv and diagnostic plots.",
    )
    args = parser.parse_args()

    run_analyze(
        series_or_notes=args.series_or_notes,
        recordings_dir=args.recordings_dir,
        threshold_n=args.threshold,
        exclude=args.exclude,
        include_excluded=args.include_excluded,
        distance_unit_override=args.distance_unit,
        zoom_ms=args.zoom_ms,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
