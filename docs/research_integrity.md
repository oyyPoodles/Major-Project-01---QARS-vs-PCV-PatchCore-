# Research integrity conventions

Every claim in code, docs and reports belongs to exactly one category:

| Category | Examples in this project |
|---|---|
| **Established (published)** | PatchCore (Roth et al., CVPR 2022); MVTec AD 1 / AD 2 benchmarks; AUROC, AUPRO; risk-coverage curves |
| **Our proposed modification** | QARS (quality-aware reliability scoring); PCV-PatchCore (not yet defined) |
| **Hypothesis** | Image quality and prediction instability indicate unreliable predictions; reliability-guided review reduces risk at a given human-review workload |
| **Verified result** | Only numbers produced by scripts in this repo, with config + seed recorded |

Rules:
- No results tables are written by hand. Results come from `results/` outputs.
- QARS is not claimed to improve raw AUROC unless experiments show it.
- The QARS score is not called "calibrated" until calibration experiments are run.
- MVTec AD 2 private test sets have no local labels; no local metric is reported on them.
