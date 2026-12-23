"""Evaluate saved PatchCore memory banks. Thin wrapper around run_patchcore.py --reuse-checkpoint.
Categories without a matching checkpoint are fitted first.

    python scripts/evaluate.py --experiment configs/experiments/ad1_patchcore_256.yaml --categories bottle
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_patchcore import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] + ["--reuse-checkpoint"]))
