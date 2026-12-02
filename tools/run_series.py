"""Run the complete analysis pipeline for one measurement series or all discovered series."""

from __future__ import annotations

import argparse
from pathlib import Path

from tools.analyze_calibration import run_calibration
from tools.analyze_notes import run_analyze
from tools.fit_distance_model import FitSummary, run_fit
from tools.mfad_io import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_RECORDINGS_ROOT,
    discover_series,
    find_notes_file,
    load_notes,
    resolve_recording_path,
)


def _run_one_series(
    series_name: str,
    notes_path: Path,
    series_dir: Path,
    output_root: Path,
    baseline_mode: str,
    include_excluded: bool,
) -> FitSummary | None:
    out_dir = output_root / series_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print(f"SERIES: {series_name} ({notes_path})")
    print("=" * 88)

    notes = load_notes(notes_path)

    # Audit CSV files in the folder against notes.txt
    csv_files = sorted(series_dir.glob("*.csv"))
    logged_ids = {e.file_id for e in notes.entries}
    empty_csvs = [p.stem for p in csv_files if p.stat().st_size == 0]
    unlogged_csvs = [p.stem for p in csv_files if p.stem not in logged_ids and p.stat().st_size > 0]
    print(
        f"CSV audit: {len(csv_files)} files in {series_dir} | "
        f"{len(notes.kick_entries(include_excluded=include_excluded))} active kicks, "
        f"{len(notes.calibration_entries())} cal, "
        f"{len(notes.excluded_entries())} excluded/skipped"
    )
    if empty_csvs:
        print(f"  Empty (0-byte) CSVs: {', '.join(empty_csvs)}")
    if unlogged_csvs:
        print(f"  Unlogged CSVs (not in notes.txt): {', '.join(unlogged_csvs)}")
    print()

    # 1. Calibration runs (if any 'cal' entries exist in notes.txt)
    cal_entries = notes.calibration_entries()
    if cal_entries:
        print("--- 1. Calibration analysis ---")
        cal_specs = [
            (resolve_recording_path(series_dir, e.file_id), e.max_load_n)
            for e in cal_entries
        ]
        run_calibration(
            cal_specs=cal_specs,
            check_notes_path=notes_path,
            recordings_dir=series_dir,
            out_path=out_dir / "calibration.png",
        )
        print()

    # 2. Basic kick analysis & waveform plots
    kicks = notes.kick_entries(include_excluded=include_excluded)
    if not kicks:
        print("No active distance-labeled kicks in notes.txt; skipping kick analysis and model fitting.")
        return None

    print("--- 2. Basic kick summary & waveforms ---")
    run_analyze(
        series_or_notes=notes_path,
        recordings_dir=series_dir,
        include_excluded=include_excluded,
        out_dir=out_dir,
    )
    print()

    # 3. Distance model fitting & LOOCV
    if len(kicks) < 3:
        print(f"Only {len(kicks)} kick(s); need at least 3 to fit distance models.")
        return None

    print("--- 3. Distance model fitting & LOOCV ---")
    summary = run_fit(
        series_or_notes=notes_path,
        recordings_dir=series_dir,
        baseline_mode=baseline_mode,
        include_excluded=include_excluded,
        out_dir=out_dir,
    )
    print()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full analysis pipeline for one series or all series under recordings/."
    )
    parser.add_argument(
        "series",
        nargs="?",
        default=None,
        help="Series name (under recordings/), series directory, or path to notes.txt.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run the pipeline for every series folder discovered under --recordings-root.",
    )
    parser.add_argument(
        "--recordings-root",
        type=Path,
        default=DEFAULT_RECORDINGS_ROOT,
        help=f"Root directory for series discovery (default: {DEFAULT_RECORDINGS_ROOT}).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Root directory for per-series outputs (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--baseline-mode",
        choices=["raw", "c0", "pre"],
        default="raw",
        help="Primary baseline mode for distance model plots & lookup table (default: raw).",
    )
    parser.add_argument(
        "--include-excluded",
        action="store_true",
        help="Include entries tagged [exclude] in the notes file.",
    )
    args = parser.parse_args()

    if args.all:
        targets = discover_series(args.recordings_root)
        if not targets:
            raise SystemExit(f"No series with notes.txt found under {args.recordings_root}")
    elif args.series is not None:
        targets = [find_notes_file(args.series, recordings_root=args.recordings_root)]
    else:
        available = [name for name, _, _ in discover_series(args.recordings_root)]
        avail_str = ", ".join(available) if available else "(none)"
        raise SystemExit(
            f"Specify a series name or --all. Available series in {args.recordings_root}: {avail_str}"
        )

    summaries: list[FitSummary] = []
    for series_name, notes_path, series_dir in targets:
        res = _run_one_series(
            series_name=series_name,
            notes_path=notes_path,
            series_dir=series_dir,
            output_root=args.output_root,
            baseline_mode=args.baseline_mode,
            include_excluded=args.include_excluded,
        )
        if res is not None:
            summaries.append(res)

    if len(summaries) > 1:
        print("=" * 88)
        print("CROSS-SERIES SUMMARY")
        print("=" * 88)
        print(
            f"{'series':<22} {'n':>3} {'best_model':<26} {'LOOCV_RMSE':>11} {'const_decel_params'}"
        )
        print("-" * 88)
        for s in summaries:
            unit = s.distance_unit or ""
            print(
                f"{s.series_name:<22} {s.n_kicks:3d} "
                f"{s.best_model.equation:<26} "
                f"{s.best_model.loocv_rmse_m:8.3f} {unit:<2} "
                f"{s.quad_model.params_desc}"
            )


if __name__ == "__main__":
    main()
