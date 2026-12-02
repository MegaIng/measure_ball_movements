"""Scaffold a new measurement series folder with a blank notes.txt from the template."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from tools.mfad_io import DEFAULT_RECORDINGS_ROOT

DEFAULT_TEMPLATE = Path("templates/notes.txt")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a new measurement series folder with a copy of templates/notes.txt."
    )
    parser.add_argument(
        "name",
        type=str,
        help="Series folder name under recordings/ (e.g. 'new_turf_2026_12').",
    )
    parser.add_argument(
        "--recordings-root",
        type=Path,
        default=DEFAULT_RECORDINGS_ROOT,
        help=f"Root directory for series folders (default: {DEFAULT_RECORDINGS_ROOT}).",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=DEFAULT_TEMPLATE,
        help=f"Notes template file to copy (default: {DEFAULT_TEMPLATE}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing notes.txt if it already exists.",
    )
    args = parser.parse_args()

    clean_name = args.name.strip()
    if not clean_name or not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", clean_name):
        raise SystemExit(
            f"Invalid series name {args.name!r}. Use letters, digits, '_', '-', or '.' (no spaces/slashes)."
        )

    if not args.template.is_file():
        raise SystemExit(f"Template not found at {args.template}")

    series_dir = args.recordings_root / clean_name
    notes_dst = series_dir / "notes.txt"

    if notes_dst.exists() and not args.force:
        raise SystemExit(
            f"{notes_dst} already exists. Pass --force to overwrite it."
        )

    series_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.template, notes_dst)

    print(f"Created measurement series folder: {series_dir}")
    print(f"Created notes file from template:  {notes_dst}")
    print("\nNext steps:")
    print(f"  1. Run the experiments while filling in {notes_dst} (instructions & checklist are inside the file)")
    print(f"  2. Copy the MFAD .csv files from the SD card into {series_dir}/")
    print(f"  3. Run analysis: pixi run series {clean_name}")


if __name__ == "__main__":
    main()
