"""Package team_submission/ into T_<leaderID>.zip with files directly at the ZIP root.

Usage:
    python scripts/package_zip.py
    python scripts/package_zip.py --pack ../CairoGo_pack_v06 --checker ../CairoGo_common/check_submission.py
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_DIR = ROOT / "team_submission"
EXCLUDE_DIRS = {"__pycache__", ".ipynb_checkpoints"}
EXCLUDE_FILES = {".gitkeep", ".DS_Store", "Thumbs.db"}


def read_leader_id() -> str:
    team_csv = SUBMISSION_DIR / "team.csv"
    with open(team_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("team_submission/team.csv is empty")
    return str(rows[0]["student_id"]).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build T_<leaderID>.zip from team_submission/.")
    parser.add_argument("--out-dir", default=str(ROOT), help="Directory to write T_<leaderID>.zip")
    parser.add_argument("--pack", default=None, help="Optional CairoGo_pack_vXX folder to run check_submission.py")
    parser.add_argument(
        "--checker",
        default=str(ROOT.parent / "CairoGo_common" / "check_submission.py"),
        help="Path to check_submission.py",
    )
    args = parser.parse_args()

    leader_id = read_leader_id()
    zip_path = Path(args.out_dir).resolve() / f"T_{leader_id}.zip"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(SUBMISSION_DIR.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(SUBMISSION_DIR)
            if any(part in EXCLUDE_DIRS for part in rel.parts) or path.name in EXCLUDE_FILES or path.suffix == ".pyc":
                continue
            zf.write(path, rel.as_posix())

    print(f"Wrote {zip_path}")

    if args.pack:
        checker = Path(args.checker).resolve()
        if not checker.exists():
            raise SystemExit(f"Checker not found: {checker}")
        subprocess.run([sys.executable, str(checker), "team", str(zip_path), str(Path(args.pack).resolve())], check=True)


if __name__ == "__main__":
    main()
