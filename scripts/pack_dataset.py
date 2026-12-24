"""Pack the local dataset into per-category tar archives for upload to Google Drive.

The dataset is only READ. Archives + manifest.json (file counts, SHA-256) are written
to a separate folder (default: <project>/dataset_archives, git-ignored).

    python scripts/pack_dataset.py                                   # all 17 categories + root docs
    python scripts/pack_dataset.py --select mvtec_ad2               # only AD 2
    python scripts/pack_dataset.py --output "D:/upload/qars_dataset"

Then upload the whole output folder to Google Drive (Drive for desktop or drive.google.com),
e.g. to My Drive/QARS/dataset_archives/. Re-running only re-packs changed categories.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.archive import pack_dataset  # noqa: E402
from src.data.dataset_registry import DEFAULT_CONFIG, DatasetRegistry  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--select", nargs="*", default=None, help='e.g. "mvtec_ad1" "mvtec_ad2/can"')
    p.add_argument("--output", type=Path, default=PROJECT_ROOT / "dataset_archives")
    args = p.parse_args(argv)
    reg = DatasetRegistry.from_config(DEFAULT_CONFIG, root=args.root)
    rep = reg.verify_manifest()
    if not rep.ok:
        print(f"dataset manifest problem: {rep.to_dict()}")
        return 2
    if args.output.resolve() == reg.root.resolve() or reg.root.resolve() in args.output.resolve().parents:
        print("refusing to write archives inside the dataset directory")
        return 2
    man = pack_dataset(reg.root, args.output, reg.select(args.select))
    total = sum(a["archive_bytes"] for a in man["archives"].values()) / 1e9
    print(f"{len(man['archives'])} archives, {total:.2f} GB in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
