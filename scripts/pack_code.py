"""Zip the project CODE (no dataset, venv, results or checkpoints) for upload to Google Drive.

Use this when the latest code is not yet pushed to GitHub. Files are those git would
track: tracked + untracked-but-not-ignored (`git ls-files -co --exclude-standard`, read-only).

    python scripts/pack_code.py                       # -> dataset_archives/../qars_code.zip
    python scripts/pack_code.py --output D:/upload/qars_code.zip
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_TOP = {"Dataset", ".venv", "results", "checkpoints", "dataset_archives"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "dataset_archives" / "qars_code.zip")
    args = p.parse_args(argv)
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=PROJECT_ROOT,
                         capture_output=True, check=True).stdout.decode().split("\0")
    files = sorted(f for f in out if f and f.split("/")[0] not in EXCLUDE_TOP and (PROJECT_ROOT / f).is_file())
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True,
                           text=True).stdout.strip() != ""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(PROJECT_ROOT / f, f)
        z.writestr("CODE_VERSION.txt", f"git_head={rev}\nuncommitted_changes={dirty}\n")
    print(f"{len(files)} files -> {args.output} (HEAD {rev[:8]}, uncommitted changes: {dirty})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
