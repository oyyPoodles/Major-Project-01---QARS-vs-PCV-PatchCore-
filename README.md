# QARS vs. PCV-PatchCore

**Reliability and Process-Conditioned Learning for Industrial Anomaly Detection Under Unseen Operating Conditions** (B.Tech major project)

> Status: **Phase 1–5 complete: dataset adapters and inspection.** PatchCore, QARS and
> PCV-PatchCore are not implemented yet. No experimental results exist.

## Layout
```
configs/        YAML configs (dataset.yaml is in use; others are placeholders)
src/data/       benchmark adapters (MVTec AD 1, AD 2), registry, inspection, loading
src/models/     patchcore.py (planned), pcv_patchcore.py (interface only; definition missing)
src/...         augmentation, quality, stability, reliability (QARS), evaluation: placeholders
src/utils/      device (CUDA/CPU), seeding, logging
scripts/        inspect_dataset.py (working), train.py / evaluate.py (placeholders)
tests/          pytest suite (synthetic fixtures + real-dataset integration checks)
docs/           dataset organization, PCV open questions, research-integrity conventions
Dataset/        local MVTec data (NOT in git)
results/        generated outputs (NOT in git)
```

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/Colab: source .venv/bin/activate)
pip install -r requirements.txt
```
The dataset root defaults to `Dataset/` (from `configs/dataset.yaml`). Override with
`--root PATH` or the `QARS_DATASET_ROOT` environment variable, e.g. on Colab:
```python
%env QARS_DATASET_ROOT=/content/drive/MyDrive/Dataset
```

## Commands
```bash
python scripts/inspect_dataset.py                        # full inspection (~2-3 min, decodes every image)
python scripts/inspect_dataset.py --quick                # header-only, fast
python scripts/inspect_dataset.py --select mvtec_ad2/can # subset
python -m pytest                                         # tests
```
Reports go to `results/dataset_inspection/`: `summary.md`, `summary.json`,
`category_summary.csv`, `records.csv`, `issues.csv`, `figures/`.

## Datasets
- MVTec AD (Bergmann et al., CVPR 2019): 15 categories.
- MVTec AD 2 (Heckler-Kram et al., arXiv:2503.21622): `can`, `sheet_metal` (2 of 8 categories).

Both are licensed CC BY-NC-SA 4.0 (non-commercial). See `docs/dataset_organization.md`.
