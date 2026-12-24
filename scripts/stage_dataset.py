"""Stage the dataset from Google Drive archives onto the Colab VM's local disk.

Reading thousands of PNGs through the Drive FUSE mount is slow and can time out;
this copies each per-category tar once (sequential read, SHA-256 verified),
extracts it to a local folder and records a marker outside the dataset tree.
The Drive archives are only read. Already-staged categories are skipped.

    python scripts/stage_dataset.py --archives /content/drive/MyDrive/QARS/dataset_archives \
        --dest /content/Dataset                       # everything
    python scripts/stage_dataset.py ... --select mvtec_ad2/can

Afterwards point the code at the staged copy:  export QARS_DATASET_ROOT=/content/Dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.archive import MANIFEST, ROOT_DOCS, archive_name, stage_archive  # noqa: E402
from src.data.dataset_registry import DEFAULT_CONFIG, DatasetRegistry  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archives", type=Path, required=True, help="Drive folder with *.tar + manifest.json")
    p.add_argument("--dest", type=Path, default=Path("/content/Dataset"))
    p.add_argument("--select", nargs="*", default=None)
    args = p.parse_args(argv)
    if args.dest.resolve() == (PROJECT_ROOT / "Dataset").resolve():
        print("refusing to stage into the project's original Dataset/ directory")
        return 2
    manifest = json.loads((args.archives / MANIFEST).read_text())["archives"]
    reg = DatasetRegistry.from_config(DEFAULT_CONFIG, root=args.dest)
    names = [archive_name(b, c) for b, c in reg.select(args.select)]
    names += [n for n in manifest if manifest[n]["category"] == ROOT_DOCS]
    missing = [n for n in names if n not in manifest or not (args.archives / n).is_file()]
    if missing:
        print(f"missing archives on Drive: {missing}")
        return 2
    marker_dir = args.dest.parent / f".{args.dest.name}_staged"
    for n in names:
        stage_archive(args.archives / n, manifest[n], args.dest, marker_dir)
    print(f"dataset staged at {args.dest}; set QARS_DATASET_ROOT={args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
