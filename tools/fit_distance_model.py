"""Fit and cross-validate kick-strength to ball-distance models with baseline comparisons."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
import numpy as np
from scipy.optimize import least_squares

from tools.mfad_io import (
    NoteEntry,
    Recording,
    find_notes_file,
    load_notes,
    load_recording,
    resolve_recording_path,
)


@dataclass
class CalibrationModel:
    c0_n: float
    mx_kg: float
    r2: float
    rmse_n: float
    source_files: list[str]


@dataclass
class KickMetrics:
    entry: NoteEntry
    recording: Recording
    peak_time_s: float
    j_raw: float
    f_raw: float
    j_c0: float
    f_c0: float
    j_pre: float
    f_pre: float
    j_imu: float
    f_imu: float
    bg_pre_n: float


@dataclass
class ModelResult:
    name: str
    feature: str
    equation: str
    params_desc: str
    predict_fn: Callable[[np.ndarray], np.ndarray]
    r2: float
    rmse_m: float
    loocv_rmse_m: float
    loocv_mae_m: float
    preds: np.ndarray
    loocv_preds: np.ndarray


@dataclass
class FitSummary:
    series_name: str
    title: str
    n_kicks: int
    distance_unit: str | None
    best_model: ModelResult
    quad_model: ModelResult
    calibration: CalibrationModel | None


def fit_calibration(cal_specs: list[tuple[Path, float | None]]) -> CalibrationModel:
    """Fit load_N = c0 + mx * accel_x on calibration recordings (each with optional |load| cap)."""
    axs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    sources: list[str] = []
    for path, max_load_n in cal_specs:
        rec = load_recording(path)
        if rec.load_n.size == 0 or rec.imu_t_s.size == 0:
            continue
        li = np.interp(rec.imu_t_s, rec.load_t_s, rec.load_n)
        mask = np.abs(li) <= max_load_n if max_load_n is not None else np.ones_like(li, dtype=bool)
        axs.append(rec.accel_x[mask])
        ys.append(li[mask])
        sources.append(path.name)

    if not axs:
        raise ValueError("No usable samples in calibration files.")

    ax_all = np.concatenate(axs)
    y_all = np.concatenate(ys)
    X = np.column_stack([np.ones(ax_all.size), ax_all])
    coef, *_ = np.linalg.lstsq(X, y_all, rcond=None)
    resid = y_all - X @ coef
    rmse = float(np.sqrt(np.mean(resid**2)))
    ss_tot = float(np.sum((y_all - np.mean(y_all)) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else float("nan")
    return CalibrationModel(
        c0_n=float(coef[0]),
        mx_kg=float(coef[1]),
        r2=r2,
        rmse_n=rmse,
        source_files=sources,
    )


def _integrate_pulse_above_bg(
    load_n: np.ndarray,
    t_s: np.ndarray,
    peak_idx: int,
    bg_n: np.ndarray,
    max_half_s: float = 0.025,
) -> tuple[float, float, int, int]:
    diff = load_n - bg_n
    tp = t_s[peak_idx]
    s = peak_idx
    while s > 0 and diff[s] > 0.0 and (tp - t_s[s]) < max_half_s:
        s -= 1
    en = peak_idx
    n = load_n.size
    while en < n - 1 and diff[en] > 0.0 and (t_s[en] - tp) < max_half_s:
        en += 1
    seg = np.maximum(diff[s : en + 1], 0.0)
    imp = float(np.trapezoid(seg, t_s[s : en + 1])) if (en - s) >= 1 else 0.0
    pk = float(np.max(diff[s : en + 1]))
    return imp, pk, s, en


def extract_kick_metrics(
    entry: NoteEntry,
    rec: Recording,
    cal: CalibrationModel | None,
    pre_window_ms: tuple[float, float] = (15.0, 7.0),
) -> KickMetrics:
    """Compute raw, c0-corrected, pre-impact-baseline, and full-IMU-compensated pulse metrics."""
    pk_i = int(np.argmax(rec.load_n))
    tp = float(rec.load_t_s[pk_i])

    j_raw, f_raw, _, _ = _integrate_pulse_above_bg(
        rec.load_n, rec.load_t_s, pk_i, np.zeros_like(rec.load_n)
    )

    c0 = cal.c0_n if cal is not None else 0.0
    j_c0, f_c0, _, _ = _integrate_pulse_above_bg(
        rec.load_n, rec.load_t_s, pk_i, np.full_like(rec.load_n, c0)
    )

    pre_lo = tp - pre_window_ms[0] / 1e3
    pre_hi = tp - pre_window_ms[1] / 1e3
    pre_mask = (rec.load_t_s >= pre_lo) & (rec.load_t_s <= pre_hi)
    bg_pre = float(np.median(rec.load_n[pre_mask])) if np.any(pre_mask) else c0
    j_pre, f_pre, _, _ = _integrate_pulse_above_bg(
        rec.load_n, rec.load_t_s, pk_i, np.full_like(rec.load_n, bg_pre)
    )

    if cal is not None and rec.imu_t_s.size > 1:
        ax_on_load = np.interp(rec.load_t_s, rec.imu_t_s, rec.accel_x)
        bg_imu = cal.c0_n + cal.mx_kg * ax_on_load
        j_imu, f_imu, _, _ = _integrate_pulse_above_bg(rec.load_n, rec.load_t_s, pk_i, bg_imu)
    else:
        j_imu, f_imu = float("nan"), float("nan")

    return KickMetrics(
        entry=entry,
        recording=rec,
        peak_time_s=tp,
        j_raw=j_raw,
        f_raw=f_raw,
        j_c0=j_c0,
        f_c0=f_c0,
        j_pre=j_pre,
        f_pre=f_pre,
        j_imu=j_imu,
        f_imu=f_imu,
        bg_pre_n=bg_pre,
    )


def _drag_distance(v0: np.ndarray, a0: float, c1: float) -> np.ndarray:
    if c1 < 1e-6:
        return (v0**2) / (2.0 * a0)
    return (v0 / c1) - (a0 / (c1**2)) * np.log(1.0 + (c1 * v0) / a0)


def _eval_model(
    name: str,
    feature: str,
    x: np.ndarray,
    y: np.ndarray,
    fit_and_predict: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    describe: Callable[[np.ndarray, np.ndarray], tuple[str, str, Callable[[np.ndarray], np.ndarray]]],
) -> ModelResult:
    eq, params_desc, pred_fn = describe(x, y)
    preds = pred_fn(x)
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((y - preds) ** 2)))

    loo_preds = np.empty_like(y)
    for i in range(y.size):
        mask = np.arange(y.size) != i
        loo_preds[i] = float(fit_and_predict(x[mask], y[mask], x[i : i + 1])[0])

    loocv_rmse = float(np.sqrt(np.mean((y - loo_preds) ** 2)))
    loocv_mae = float(np.mean(np.abs(y - loo_preds)))
    return ModelResult(
        name=name,
        feature=feature,
        equation=eq,
        params_desc=params_desc,
        predict_fn=pred_fn,
        r2=r2,
        rmse_m=rmse,
        loocv_rmse_m=loocv_rmse,
        loocv_mae_m=loocv_mae,
        preds=preds,
        loocv_preds=loo_preds,
    )


def build_candidate_models(
    x: np.ndarray,
    y: np.ndarray,
    feature_label: str,
    is_impulse: bool,
    ball_mass_kg: float | None,
    gravity_ms2: float | None,
) -> list[ModelResult]:
    """Fit 1-param quadratic, 2-param power-law, 2-param linear, and optional Coulomb+viscous drag."""
    models: list[ModelResult] = []

    def _quad_fp(xm: np.ndarray, ym: np.ndarray, xq: np.ndarray) -> np.ndarray:
        k = float(np.dot(xm**2, ym) / np.dot(xm**2, xm**2))
        return k * (xq**2)

    def _quad_desc(xm: np.ndarray, ym: np.ndarray):
        k = float(np.dot(xm**2, ym) / np.dot(xm**2, xm**2))
        extra = ""
        if is_impulse and ball_mass_kg is not None and k > 0:
            a_eff = 1.0 / (2.0 * (ball_mass_kg**2) * k)
            if gravity_ms2:
                extra = f", a_eff={a_eff:.3f} m/s^2, mu_eff={a_eff / gravity_ms2:.4f}"
            else:
                extra = f", a_eff={a_eff:.3f} m/s^2"
        return (
            f"d = {k:.3g} * {feature_label}^2",
            f"k={k:.4g}{extra}",
            lambda xq, _k=k: _k * (xq**2),
        )

    models.append(_eval_model("Quadratic (const decel)", feature_label, x, y, _quad_fp, _quad_desc))

    def _pow_fp(xm: np.ndarray, ym: np.ndarray, xq: np.ndarray) -> np.ndarray:
        b, log_a = np.polyfit(np.log(xm), np.log(ym), 1)
        return np.exp(log_a) * (xq**b)

    def _pow_desc(xm: np.ndarray, ym: np.ndarray):
        b, log_a = np.polyfit(np.log(xm), np.log(ym), 1)
        a = float(np.exp(log_a))
        return (
            f"d = {a:.3g} * {feature_label}^{b:.2f}",
            f"a={a:.4g}, b={b:.4f}",
            lambda xq, _a=a, _b=float(b): _a * (xq**_b),
        )

    models.append(_eval_model("Power law", feature_label, x, y, _pow_fp, _pow_desc))

    def _lin_fp(xm: np.ndarray, ym: np.ndarray, xq: np.ndarray) -> np.ndarray:
        a, b = np.polyfit(xm, ym, 1)
        return a * xq + b

    def _lin_desc(xm: np.ndarray, ym: np.ndarray):
        a, b = np.polyfit(xm, ym, 1)
        return (
            f"d = {a:.3g} * {feature_label} {b:+.3f}",
            f"slope={a:.4g}, intercept={b:+.4f}",
            lambda xq, _a=float(a), _b=float(b): _a * xq + _b,
        )

    models.append(_eval_model("Linear", feature_label, x, y, _lin_fp, _lin_desc))

    if is_impulse and ball_mass_kg is not None:
        m = ball_mass_kg

        def _fit_drag(xm: np.ndarray, ym: np.ndarray) -> tuple[float, float]:
            v0 = xm / m
            res = least_squares(
                lambda p: _drag_distance(v0, p[0], p[1]) - ym,
                x0=[0.3, 0.3],
                bounds=([1e-3, 0.0], [10.0, 20.0]),
            )
            return float(res.x[0]), float(res.x[1])

        def _drag_fp(xm: np.ndarray, ym: np.ndarray, xq: np.ndarray) -> np.ndarray:
            a0, c1 = _fit_drag(xm, ym)
            return _drag_distance(xq / m, a0, c1)

        def _drag_desc(xm: np.ndarray, ym: np.ndarray):
            a0, c1 = _fit_drag(xm, ym)
            mu_str = f", mu0={a0 / gravity_ms2:.4f}" if gravity_ms2 else ""
            return (
                f"dv/dt = -{a0:.2f} - {c1:.2f}*v",
                f"a0={a0:.4f} m/s^2{mu_str}, c1={c1:.4f} 1/s",
                lambda xq, _a0=a0, _c1=c1, _m=m: _drag_distance(xq / _m, _a0, _c1),
            )

        models.append(
            _eval_model("Coulomb + viscous drag", feature_label, x, y, _drag_fp, _drag_desc)
        )

    return models


def _plot_compensation_comparison(
    metrics: list[KickMetrics],
    cal: CalibrationModel | None,
    title: str,
    distance_unit: str | None,
    zoom_ms: float,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    n = len(metrics)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.2 * rows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()
    unit_s = f" {distance_unit}" if distance_unit else ""

    fig.suptitle(
        f"{title} — Raw vs pre-impact baseline vs full-IMU compensation (+/-{zoom_ms:.0f} ms)",
        fontsize=12,
    )

    for ax, km in zip(axes_flat, metrics):
        r = km.recording
        tp = km.peak_time_s
        half_s = zoom_ms / 1e3
        mask = (r.load_t_s >= tp - half_s) & (r.load_t_s <= tp + half_s)
        t_rel = (r.load_t_s[mask] - tp) * 1e3

        raw_seg = r.load_n[mask]
        pre_seg = raw_seg - km.bg_pre_n

        ax.plot(t_rel, raw_seg, lw=1.0, color="tab:green", label="raw load")
        ax.plot(t_rel, pre_seg, lw=1.0, ls="--", color="tab:blue", label="load - bg_pre")
        if cal is not None and r.imu_t_s.size > 1:
            ax_on_load = np.interp(r.load_t_s[mask], r.imu_t_s, r.accel_x)
            imu_seg = raw_seg - (cal.c0_n + cal.mx_kg * ax_on_load)
            ax.plot(t_rel, imu_seg, lw=0.9, alpha=0.75, color="tab:red", label="load - (c0+mx*ax)")

        ax.axhline(0.0, color="gray", ls=":", lw=0.8)
        ax.set_title(
            f"{km.entry.file_id}: d={km.entry.distance:g}{unit_s} | "
            f"J_raw={km.j_raw:.3f}, J_pre={km.j_pre:.3f}",
            fontsize=8.5,
        )
        ax.set_xlabel("t - t_peak (ms)")
        ax.set_ylabel("force (N)")
        ax.grid(True, alpha=0.3)

    axes_flat[0].legend(loc="upper right", fontsize=7.5)
    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_model_fits(
    metrics: list[KickMetrics],
    j_models: list[ModelResult],
    f_models: list[ModelResult],
    j_vals: np.ndarray,
    f_vals: np.ndarray,
    feature_mode: str,
    title: str,
    distance_label: str,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    d = np.array([km.entry.distance for km in metrics], dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    fig.suptitle(
        f"{title} — Distance mapping models (baseline mode: {feature_mode}, n={len(metrics)})",
        fontsize=12,
    )

    colors = ["tab:purple", "tab:blue", "tab:gray", "tab:orange"]
    styles = ["-", "-", "--", "-."]

    for ax, xvals, models, xlabel in [
        (axes[0], j_vals, j_models, f"Kick impulse J_{feature_mode} (N*s)"),
        (axes[1], f_vals, f_models, f"Peak load F_{feature_mode} (N)"),
    ]:
        for km, xv, yv in zip(metrics, xvals, d):
            has_note = bool(km.entry.note)
            marker = "^" if km.entry.is_reverse else "o"
            ax.scatter(
                xv,
                yv,
                s=60,
                marker=marker,
                facecolors="none" if has_note else "black",
                edgecolors="tab:red" if has_note else "black",
                linewidths=1.5,
                zorder=5,
            )
            ax.annotate(
                km.entry.file_id,
                (xv, yv),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8.5,
            )

        x_grid = np.linspace(1e-4, float(np.max(xvals)) * 1.08, 200)
        for idx, mres in enumerate(models):
            y_grid = mres.predict_fn(x_grid)
            ax.plot(
                x_grid,
                y_grid,
                color=colors[idx % len(colors)],
                ls=styles[idx % len(styles)],
                lw=1.6,
                label=f"{mres.name}: {mres.equation}\n   (LOOCV RMSE={mres.loocv_rmse_m:.3f})",
            )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(distance_label)
        ax.set_xlim(left=0.0)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=7.8)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_residuals(
    metrics: list[KickMetrics],
    models: list[ModelResult],
    title: str,
    distance_unit: str | None,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    unit_s = f" ({distance_unit})" if distance_unit else ""
    d = np.array([km.entry.distance for km in metrics], dtype=np.float64)
    x_pos = np.arange(len(metrics))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), constrained_layout=True)
    fig.suptitle(f"{title} — Leave-One-Out Cross-Validation (LOOCV) diagnostics", fontsize=12)

    colors = ["tab:purple", "tab:blue", "tab:gray", "tab:orange"]

    ax = axes[0]
    lim = float(np.max(d)) * 1.12
    ax.plot([0, lim], [0, lim], ls="--", color="black", lw=1.0, alpha=0.6, label="ideal (y = x)")
    for idx, mres in enumerate(models):
        ax.scatter(
            d,
            mres.loocv_preds,
            s=45,
            color=colors[idx % len(colors)],
            alpha=0.85,
            label=f"{mres.name} (RMSE={mres.loocv_rmse_m:.3f})",
        )
    best_m = min(models, key=lambda m: m.loocv_rmse_m)
    for km, actual, pred in zip(metrics, d, best_m.loocv_preds):
        ax.annotate(km.entry.file_id, (actual, pred), textcoords="offset points", xytext=(4, 3), fontsize=8)
    ax.set_xlabel(f"Measured distance{unit_s}")
    ax.set_ylabel(f"LOOCV predicted distance{unit_s}")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    width = 0.8 / max(len(models), 1)
    for idx, mres in enumerate(models):
        offset = (idx - (len(models) - 1) / 2.0) * width
        resid = mres.loocv_preds - d
        ax.bar(
            x_pos + offset,
            resid,
            width=width * 0.9,
            color=colors[idx % len(colors)],
            alpha=0.85,
            label=mres.name,
        )
    ax.axhline(0.0, color="black", lw=0.9)
    labels = [
        f"{km.entry.file_id}{'*' if km.entry.is_reverse else ''}\n({km.entry.distance:g})"
        for km in metrics
    ]
    ax.set_xticks(x_pos, labels, fontsize=8.5)
    ax.set_ylabel(f"LOOCV error: predicted - measured{unit_s}")
    ax.set_xlabel("Recording ID (measured distance; * = reverse)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_fit(
    series_or_notes: str | Path,
    recordings_dir: Path | None = None,
    cal_files: list[Path] | None = None,
    cal_max_load: float | None = None,
    no_cal: bool = False,
    baseline_mode: str = "raw",
    exclude: list[str] | None = None,
    include_excluded: bool = False,
    zoom_ms: float = 25.0,
    out_dir: Path | None = None,
) -> FitSummary:
    """Fit kick-strength to distance models for a series or notes file."""
    series_name, notes_path, default_rec_dir = find_notes_file(series_or_notes)
    rec_dir = recordings_dir or default_rec_dir
    notes = load_notes(notes_path)
    excluded = set(exclude or [])

    cal_specs: list[tuple[Path, float | None]] = []
    if not no_cal:
        if cal_files:
            cal_specs = [(p, cal_max_load) for p in cal_files]
        else:
            for ce in notes.calibration_entries():
                cap = cal_max_load if cal_max_load is not None else ce.max_load_n
                cal_specs.append((resolve_recording_path(rec_dir, ce.file_id), cap))

    cal: CalibrationModel | None = None
    if cal_specs:
        cal = fit_calibration(cal_specs)
        print(
            f"Calibration ({', '.join(cal.source_files)}): "
            f"load = {cal.c0_n:+.4f} + ({cal.mx_kg:+.4f}) * ax "
            f"(m_head ~ {-cal.mx_kg * 1000:.1f} g, R^2={cal.r2:.4f}, RMSE={cal.rmse_n:.4f} N)\n"
        )

    metrics: list[KickMetrics] = []
    for entry in notes.kick_entries(include_excluded=include_excluded):
        if entry.file_id in excluded:
            continue
        rec = load_recording(resolve_recording_path(rec_dir, entry.file_id))
        metrics.append(extract_kick_metrics(entry, rec, cal))

    if len(metrics) < 3:
        raise SystemExit(f"Need at least 3 distance-labeled kicks in {notes_path} (found {len(metrics)}).")

    d = np.array([km.entry.distance for km in metrics], dtype=np.float64)
    g_vals = [km.recording.gravity_ms2 for km in metrics if km.recording.gravity_ms2]
    g_mean = float(np.mean(g_vals)) if g_vals else None
    has_metric_ball = (
        notes.ball_mass_kg is not None
        and notes.ball_mass_kg > 0
        and (notes.distance_unit or "").lower() == "m"
    )
    ball_mass = notes.ball_mass_kg if has_metric_ball else None

    title = notes.title or series_name
    print(f"Dataset: {title} (n={len(metrics)})")
    print(
        f"{'id':<4} {'dist':>5} {'bg_pre':>7} | "
        f"{'J_raw':>7} {'J_c0':>7} {'J_pre':>7} {'J_imu':>7} | "
        f"{'F_raw':>6} {'F_pre':>6}  note"
    )
    print("-" * 88)
    for km in metrics:
        tag_s = " ".join(f"[{t}]" for t in km.entry.tags)
        note_s = f"{tag_s} {km.entry.note}".strip()
        print(
            f"{km.entry.file_id:<4} {km.entry.distance:5.2f} {km.bg_pre_n:+7.2f} | "
            f"{km.j_raw:7.4f} {km.j_c0:7.4f} {km.j_pre:7.4f} {km.j_imu:7.4f} | "
            f"{km.f_raw:6.2f} {km.f_pre:6.2f}  {note_s}"
        )

    mode_map = {
        "raw": (
            np.array([km.j_raw for km in metrics]),
            np.array([km.f_raw for km in metrics]),
        ),
        "c0": (
            np.array([km.j_c0 for km in metrics]),
            np.array([km.f_c0 for km in metrics]),
        ),
        "pre": (
            np.array([km.j_pre for km in metrics]),
            np.array([km.f_pre for km in metrics]),
        ),
    }
    if cal is not None:
        mode_map["imu"] = (
            np.array([km.j_imu for km in metrics]),
            np.array([km.f_imu for km in metrics]),
        )

    print("\nBaseline-mode comparison on impulse J (evaluated by LOOCV):")
    all_model_rows: list[ModelResult] = []
    for mode_name, (j_arr, _) in mode_map.items():
        if np.any(np.isnan(j_arr)):
            continue
        j_mods = build_candidate_models(j_arr, d, f"J_{mode_name}", True, ball_mass, g_mean)
        print(f"  [{mode_name}]")
        for mr in j_mods:
            print(
                f"    {mr.name:<24}: {mr.equation:<28} | "
                f"R^2={mr.r2:.4f}, RMSE={mr.rmse_m:.3f}, "
                f"LOOCV RMSE={mr.loocv_rmse_m:.3f} (MAE={mr.loocv_mae_m:.3f}) | {mr.params_desc}"
            )
            all_model_rows.append(mr)

    j_prim, f_prim = mode_map[baseline_mode]
    j_models = build_candidate_models(j_prim, d, f"J_{baseline_mode}", True, ball_mass, g_mean)
    f_models = build_candidate_models(f_prim, d, f"F_{baseline_mode}", False, None, None)

    print(f"\nPeak-force models (baseline mode: {baseline_mode}):")
    for mr in f_models:
        print(
            f"  {mr.name:<24}: {mr.equation:<28} | "
            f"R^2={mr.r2:.4f}, RMSE={mr.rmse_m:.3f}, "
            f"LOOCV RMSE={mr.loocv_rmse_m:.3f} (MAE={mr.loocv_mae_m:.3f})"
        )
        all_model_rows.append(mr)

    # Directionality check if [reverse] kicks exist
    rev_mask = np.array([km.entry.is_reverse for km in metrics], dtype=bool)
    if np.any(rev_mask) and np.any(~rev_mask):
        best_j = min(j_models, key=lambda m: m.loocv_rmse_m)
        signed_err = d - best_j.preds  # positive => rolled farther than model
        print(
            f"\nDirection check ({best_j.name}, measured - predicted): "
            f"forward (n={int(np.sum(~rev_mask))}) mean={float(np.mean(signed_err[~rev_mask])):+.3f}, "
            f"reverse (n={int(np.sum(rev_mask))}) mean={float(np.mean(signed_err[rev_mask])):+.3f}"
        )

    # Inverse lookup table over the observed distance range (no extrapolation)
    d_min, d_max = float(np.min(d)), float(np.max(d))
    step = 0.5 if (d_max - d_min) >= 1.0 else 0.25
    targets = np.arange(math.ceil(d_min / step) * step, d_max + 1e-9, step)
    if targets.size > 0:
        b_j, log_aj = np.polyfit(np.log(j_prim), np.log(d), 1)
        a_j = float(np.exp(log_aj))
        k_j = float(np.dot(j_prim**2, d) / np.dot(j_prim**2, j_prim**2))

        b_f, log_af = np.polyfit(np.log(f_prim), np.log(d), 1)
        a_f = float(np.exp(log_af))

        unit_s = f" ({notes.distance_unit})" if notes.distance_unit else ""
        print(
            f"\nInverse lookup within observed range [{d_min:g}, {d_max:g}]{unit_s} "
            f"(baseline mode: {baseline_mode}):"
        )
        print(
            f"  {'target_d':>8} | {'J_pow (Ns)':>11} {'J_quad (Ns)':>12} | {'F_pow (N)':>10}"
            + (f" | {'v0_pow (m/s)':>12}" if ball_mass else "")
        )
        for td in targets:
            jp = (td / a_j) ** (1.0 / b_j)
            jq = math.sqrt(td / k_j)
            fp = (td / a_f) ** (1.0 / b_f)
            v0_col = f" | {jp / ball_mass:12.2f}" if ball_mass else ""
            print(f"  {td:8.2f} | {jp:11.4f} {jq:12.4f} | {fp:10.2f}{v0_col}")

    if out_dir is not None:
        matplotlib.use("Agg")
        out_dir.mkdir(parents=True, exist_ok=True)

        with (out_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(
                ["feature", "model", "equation", "params", "r2", "rmse", "loocv_rmse", "loocv_mae"]
            )
            for mr in all_model_rows:
                w.writerow(
                    [
                        mr.feature,
                        mr.name,
                        mr.equation,
                        mr.params_desc,
                        f"{mr.r2:.5f}",
                        f"{mr.rmse_m:.5f}",
                        f"{mr.loocv_rmse_m:.5f}",
                        f"{mr.loocv_mae_m:.5f}",
                    ]
                )

        dist_label = f"distance ({notes.distance_unit})" if notes.distance_unit else "distance"
        _plot_compensation_comparison(
            metrics,
            cal,
            title,
            notes.distance_unit,
            zoom_ms=zoom_ms,
            out_path=out_dir / "compensation_comparison.png",
        )
        _plot_model_fits(
            metrics,
            j_models,
            f_models,
            j_prim,
            f_prim,
            baseline_mode,
            title,
            dist_label,
            out_path=out_dir / "model_fits.png",
        )
        _plot_residuals(
            metrics,
            j_models,
            title,
            notes.distance_unit,
            out_path=out_dir / "residuals.png",
        )
        print(f"\nWrote model_comparison.csv and plots to {out_dir}")

    return FitSummary(
        series_name=series_name,
        title=title,
        n_kicks=len(metrics),
        distance_unit=notes.distance_unit,
        best_model=min(j_models, key=lambda m: m.loocv_rmse_m),
        quad_model=j_models[0],
        calibration=cal,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline compensations and fit kick-strength to distance models."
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
        help="Directory containing .csv files (default: parent of notes file).",
    )
    parser.add_argument(
        "--cal-files",
        nargs="*",
        type=Path,
        default=None,
        help="Optional explicit calibration .csv files (default: auto-read 'cal' entries from notes).",
    )
    parser.add_argument(
        "--cal-max-load",
        type=float,
        default=None,
        help="Optional |load| cap (N) override for calibration files.",
    )
    parser.add_argument(
        "--no-cal",
        action="store_true",
        help="Skip calibration even if 'cal' entries exist in notes.",
    )
    parser.add_argument(
        "--baseline-mode",
        choices=["raw", "c0", "pre"],
        default="raw",
        help="Primary baseline compensation for model plots and lookup table (default: raw).",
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
        "--zoom-ms",
        type=float,
        default=25.0,
        help="Half-width (ms) for compensation waveform plot (default: 25).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write model CSVs and diagnostic figures.",
    )
    args = parser.parse_args()

    run_fit(
        series_or_notes=args.series_or_notes,
        recordings_dir=args.recordings_dir,
        cal_files=args.cal_files,
        cal_max_load=args.cal_max_load,
        no_cal=args.no_cal,
        baseline_mode=args.baseline_mode,
        exclude=args.exclude,
        include_excluded=args.include_excluded,
        zoom_ms=args.zoom_ms,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
