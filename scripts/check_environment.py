"""Validate the runtime environment (versions, CUDA, cuDNN, Anomalib) and save a JSON record.

    python scripts/check_environment.py                 # report; CUDA optional
    python scripts/check_environment.py --require-cuda  # exit 1 unless CUDA really works (Colab)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.cuda_check import check_environment  # noqa: E402
from src.utils.environment import collect_environment  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument("--results-root", type=Path,
                   default=Path(os.environ.get("QARS_RESULTS_ROOT", PROJECT_ROOT / "results")))
    args = p.parse_args(argv)
    res = check_environment(require_cuda=args.require_cuda)
    res["environment"] = collect_environment(PROJECT_ROOT)
    for c in res["checks"]:
        flag = "PASS" if c["ok"] else ("FAIL" if c["required"] else "warn")
        print(f"[{flag}] {c['check']} {c['detail']}")
    for k, v in res["info"].items():
        print(f"  {k}: {v}")
    out = args.results_root / "env"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"environment_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=2, default=str))
    print(f"{'OK' if res['ok'] else 'NOT OK'}; record: {path}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
