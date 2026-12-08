"""Move DOL disclosure files from a downloads folder into data/raw and verify them.

Usage: python scripts/import_dol_downloads.py [download_dir]   (default: ~/Downloads)

Files are matched by name against scripts/dol_manifest.csv. A file is accepted only if
its size equals the size DOL reports and it opens as a zip archive (every .xlsx is one),
so half-finished or corrupted downloads are left where they are and reported. Safe to
re-run: files already in data/raw are re-checked, not moved again.
"""

from __future__ import annotations

import csv
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "scripts" / "dol_manifest.csv"
RAW = ROOT / "data" / "raw"
# Browsers rename repeat downloads: "file (1).xlsx" (Chrome/Safari) or "file-1.xlsx".
DUPLICATE = re.compile(r"^(?P<stem>.+?)(?: \(\d+\)|-\d+)(?P<ext>\.xlsx)$")


def is_valid(path: Path, expected: int) -> bool:
    return path.stat().st_size == expected and zipfile.is_zipfile(path)


def main(download_dir: Path) -> int:
    with MANIFEST.open() as f:
        manifest = {row["file"]: row for row in csv.DictReader(f)}

    # Map each manifest name to candidate files in the downloads folder, duplicates included.
    candidates: dict[str, list[Path]] = {name: [] for name in manifest}
    for path in download_dir.glob("*.xlsx"):
        name = path.name
        match = DUPLICATE.match(name)
        if name not in manifest and match and match["stem"] + match["ext"] in manifest:
            name = match["stem"] + match["ext"]
        if name in manifest:
            candidates[name].append(path)

    moved, ok, problems = 0, 0, []
    for name, row in manifest.items():
        expected = int(row["bytes"])
        target = RAW / row["dest"] / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and is_valid(target, expected):
            ok += 1
            continue
        good = [p for p in candidates[name] if is_valid(p, expected)]
        if good:
            shutil.move(str(good[0]), target)
            moved += 1
            ok += 1
        elif candidates[name] or target.exists():
            problems.append(f"incomplete or corrupt: {name} (expected {expected:,} bytes)")
        else:
            problems.append(f"missing: {name}")

    partial = [p.name for p in download_dir.iterdir() if p.suffix in {".crdownload", ".download"}]
    print(f"Moved {moved} file(s). Verified {ok} of {len(manifest)} DOL files in data/raw.")
    if partial:
        print(f"Still downloading ({len(partial)}): wait, then run this script again.")
    for line in problems:
        print("  " + line)
    if problems:
        print("Re-download the files above from scripts/dol_downloads.html, then re-run.")
    return 0 if not problems else 1


if __name__ == "__main__":
    folder = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "Downloads"
    sys.exit(main(folder))
