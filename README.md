# QARS vs. PCV-PatchCore

**Reliability and Process-Conditioned Learning for Industrial Anomaly Detection Under Unseen Operating Conditions** (B.Tech major project)

> Status: **Phase 6: PatchCore baseline implemented and unit-tested; pilot runs only.**
> No full-benchmark results exist. QARS and PCV-PatchCore are not implemented.

## Layout
```
configs/        YAML configs (dataset.yaml is in use; others are placeholders)
src/data/       benchmark adapters (MVTec AD 1, AD 2), registry, inspection, loading
src/models/     patchcore.py (Anomalib PatchCore + streaming memory bank), tiling.py,
                input_pipeline.py (resize / tile views), pcv_patchcore.py (interface only)
src/evaluation/ metrics.py (AUROC, AUPRO, confusion), visualization.py
src/experiments/patchcore_runner.py   benchmark protocols, outputs, metadata
src/...         augmentation, quality, stability, reliability (QARS): placeholders
src/utils/      device (CUDA/CPU), seeding, logging
scripts/        inspect_dataset.py, run_patchcore.py, train.py (fit only), evaluate.py
                (reuse memory bank), compare_resolutions.py
tests/          pytest suite (synthetic fixtures + real-dataset integration checks)
docs/           dataset organization, PCV open questions, research-integrity conventions
Dataset/        local MVTec data (NOT in git)
results/        generated outputs (NOT in git)
```

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux: source .venv/bin/activate)
pip install -r requirements.txt                     # pinned, tested versions (see requirements-lock.txt)
```
Colab (GPU): `notebooks/colab_patchcore.ipynb` + `requirements-colab.txt` (keeps Colab's CUDA torch);
step-by-step guide incl. dataset upload to Drive: `docs/colab_guide.md`.
The first run downloads the Wide-ResNet-50-2 ImageNet weights (`timm/wide_resnet50_2.tv_in1k`, ~270 MB).
The dataset root defaults to `Dataset/` (from `configs/dataset.yaml`). Override with
`--root PATH` or the `QARS_DATASET_ROOT` environment variable, e.g. on Colab:
On Colab the notebook stages the dataset to `/content/Dataset` and sets `QARS_DATASET_ROOT`,
`QARS_RESULTS_ROOT`, `QARS_CHECKPOINT_ROOT` (Google Drive) and `QARS_SCRATCH_ROOT`.

## Commands
```bash
python scripts/inspect_dataset.py                        # full inspection (~2-3 min, decodes every image)
python scripts/inspect_dataset.py --quick                # header-only, fast
python scripts/inspect_dataset.py --select mvtec_ad2/can # subset
python -m pytest                                         # tests (~1.5 min, no downloads)

# PatchCore baseline (categories run one at a time)
python scripts/run_patchcore.py --experiment configs/experiments/ad1_patchcore_256.yaml --categories bottle
python scripts/run_patchcore.py --experiment configs/experiments/ad2_patchcore_resize256.yaml --categories can
python scripts/run_patchcore.py --experiment configs/experiments/ad2_patchcore_resize512.yaml --categories can
python scripts/run_patchcore.py --experiment configs/experiments/ad2_patchcore_tile512.yaml   --categories can
python scripts/compare_resolutions.py                    # aggregate measured A/B/C results
python scripts/aggregate_results.py                      # AD 1 / AD 2 tables from COMPLETED runs

# Local CPU execution (docs/cpu_execution.md): same method configs + execution-only overlay
python scripts/run_patchcore.py --experiment configs/experiments/ad1_patchcore_256.yaml --categories bottle --runtime configs/runtime/cpu_local.yaml
python scripts/profile_cpu.py --experiment configs/experiments/ad1_patchcore_256.yaml --category bottle   # CPU/RAM/kNN profile
python scripts/compare_runs.py --a <run_dir_a> --b <run_dir_b>             # metric/score/timing comparison

# Colab / GPU support
python scripts/check_environment.py --require-cuda       # runtime CUDA validation (JSON record)
python scripts/gpu_smoke_test.py                         # GPU smoke test on real images (results/smoke/)
python scripts/pack_dataset.py                           # per-category tar archives for Drive (read-only)
python scripts/stage_dataset.py --archives DIR --dest /content/Dataset   # Colab: verify + extract
python scripts/pack_code.py                              # code zip if not pushed
```
Re-running is safe: categories with `COMPLETE.json` are skipped (never overwritten), partial
folders are archived, a changed configuration under the same experiment name is refused.
Options: `--device cuda|cpu`, `--reuse-checkpoint` (evaluate a saved memory bank),
`--fit-only`, `--max-images N` (DEBUG subset, written under `results/smoke/`; not a valid baseline),
`--results-root`, `--checkpoint-root`. Details: `docs/patchcore_baseline.md`.
Reports go to `results/dataset_inspection/`: `summary.md`, `summary.json`,
`category_summary.csv`, `records.csv`, `issues.csv`, `figures/`.

## Datasets
- MVTec AD (Bergmann et al., CVPR 2019): 15 categories.
- MVTec AD 2 (Heckler-Kram et al., arXiv:2503.21622): `can`, `sheet_metal` (2 of 8 categories).

Both are licensed CC BY-NC-SA 4.0 (non-commercial). See `docs/dataset_organization.md`.
