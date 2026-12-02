# measure_ball_floor

Analysis tools for mapping ball kick strength (measured with the Mobile Force Application Device, MFAD) to ball rolling distance on different floors.

## Repository Layout

```text
measure_ball_floor/
├── pixi.toml                   # Python dependencies and CLI tasks
├── templates/
│   └── notes.txt               # Blank notes template with protocol & checklist
├── recordings/
│   └── <series_name>/          # One folder per measurement series
│       ├── notes.txt           # Manual measurements, metadata, and cal tags
│       └── 00.csv, 01.csv, ... # Raw MFAD CSV files copied from SD card
├── analysis_output/
│   └── <series_name>/          # Generated CSV tables and diagnostic plots
└── tools/                      # Python analysis scripts
```

## Adding a New Measurement Series

1. **Create a new series folder from the template:**
   ```bash
   pixi run new-series my_new_floor
   ```
   This creates `recordings/my_new_floor/` with a fresh `notes.txt` copied from [templates/notes.txt](templates/notes.txt).

2. **Run the experiments while filling in `recordings/my_new_floor/notes.txt`** (follow the protocol checklist inside [templates/notes.txt](templates/notes.txt) or below).

3. **Copy the `.csv` files from the SD card** into `recordings/my_new_floor/`.

4. **Run the full analysis pipeline for the series:**
   ```bash
   pixi run series my_new_floor
   ```
   Outputs (tables and plots) are written to `analysis_output/my_new_floor/`.

5. **Re-run all series at once** (plus a cross-series summary):
   ```bash
   pixi run all-series
   ```

## Notes File Format

The format is designed to be quick to type in any plain-text editor, easy to extend with custom fields/notes, and unambiguous to parse:

- Lines starting with `#` and blank lines are ignored.
- **Metadata header** (above `--- measurements ---`): simple `key: value` lines.
  - Standard recognized keys: `field`, `date`, `ball_mass` (e.g. `168g` or `0.168kg`), `ball_circumference` (e.g. `43cm`), `distance_unit` (e.g. `m`).
  - Any additional `key: value` lines (e.g. `ball_pressure: 0.6 bar`, `strike_height: center`, `floor_condition: dry`) are preserved automatically.
- **Measurements table** (below `--- measurements ---`): whitespace-separated rows:
  ```text
  <file_id>  <distance_or_type>  [optional free-text notes, [tags], key=value]
  ```
  - `<distance_or_type>` can be:
    - a **number** (e.g. `2.1`) for a ball kick distance,
    - `cal` for a calibration recording (air swings, static orientation hold) — automatically picked up by `pixi run series`,
    - `skip` or `bad` for discarded recordings kept for traceability,
    - `---` (or `ref`) for other non-distance reference recordings.
  - Optional inline `[tags]` anywhere in the note:
    - `[exclude]` — keeps the measured distance in the notes/audit log while excluding the kick from model fitting by default.
    - `[reverse]` — marks an opposite-direction (180°) kick for slope/grain checks.
    - Any other `[custom_tag]` is preserved verbatim.
  - Optional inline `key=value` attributes:
    - `dir=<angle|forward|reverse>` — records kick direction in degrees (`-360` to `360`, e.g. `dir=90`, `dir=180`); angles within 45° of 180° (`135°..225°` / `-225°..-135°`) are treated as reverse.
    - `max_load=5N` on a `cal` line caps `|load|` when fitting that calibration file (useful if a static hold includes an accidental bump or ceiling press).

## Test & Calibration Protocol

### Calibration runs (`cal`, ~1 minute per series)
- **Static orientation hold (1 file):** Hold the device still for 2–3 s each horizontally, straight up, and straight down without touching anything. Measures zero offset ($c_0$) and hitting-head mass ($m_{\text{head}}$).
- **Air swings (1 file):** Perform 2–3 normal kicking swings in mid-air without contacting the ball or floor. Confirms dynamic inertia compensation against the static hold.
- *(Optional)* **Known-weight check:** Hang a known mass or press steadily onto a scale to check load-cell scale factor drift.

### Ball-kick runs (~12–20 clean kicks)
- Start recording 1–2 s before the swing, kick cleanly through the center of the ball, and stop 1–2 s after (wait for the SD write to finish to prevent 0-byte files).
- **Weak kicks (3–4 runs, ~0.3–1.0 m):** Constrains low-speed rolling behavior.
- **Medium kicks (4–6 runs, ~1.0–2.5 m):** Include 3–4 repeats at similar strength to measure natural scatter.
- **Strong kicks (3–5 runs, ~2.5–4.5+ m):** Anchors the upper end of the distance curve.
- **Opposite-direction kicks (3–4 runs, tag `[reverse]`):** Kick 180° in the opposite direction on the same strip to check floor slope or turf grain directionality.
- Log bad/floor-contact kicks as `skip` or with `[exclude]` so every SD-card CSV is documented.

## Individual CLI Tools

All scripts can also be invoked directly via `pixi run`:

- `pixi run new-series <name>` — scaffold `recordings/<name>/notes.txt` from the template.
- `pixi run series <name>` — run the full pipeline (summary, calibration, waveforms, fits, LOOCV) for one series.
- `pixi run all-series` — run the full pipeline for every series under `recordings/`.
- `pixi run summarize <recordings_dir>` — list timing, load stats, and marks for every `.csv` in a directory.
- `pixi run inspect <file.csv> [--out plot.png]` — inspect and plot full + zoomed load & IMU waveforms for a single recording.
- `pixi run analyze <notes.txt> [--out-dir dir]` — waveform grids, basic correlations, and `summary.csv`.
- `pixi run calibrate <cal1.csv ...> [--max-load 5] [--check-notes notes.txt]` — fit and verify gravity/inertia compensation.
- `pixi run fit <notes.txt> [--cal-files ...] [--baseline-mode raw|c0|pre] [--out-dir dir]` — compare baseline compensations, fit distance models with LOOCV, and print an inverse kick-strength lookup table.
- `pixi run test` — run the `pytest` suite with coverage report over `tools/`.
