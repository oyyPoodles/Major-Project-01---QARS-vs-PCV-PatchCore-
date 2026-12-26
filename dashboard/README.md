# QARS vs PCV: research dashboard

A read-only Streamlit application that shows the project's real state: the datasets on disk, the
PatchCore baseline, completed experiment results, live machine resources, and the implementation
status of the proposed QARS and PCV-PatchCore modules.

Nothing on screen is typed in by hand. Every number comes from a project file. If a file is missing,
the dashboard says so; it never fills the gap with a placeholder value.

## Launch

From the project root, with the project virtual environment:

```powershell
.venv\Scripts\activate
streamlit run dashboard/app.py
# or, without activating:
.venv\Scripts\python -m streamlit run dashboard/app.py
```

The dashboard opens at http://localhost:8501. Settings are in `.streamlit/config.toml`: dark theme,
usage statistics off, and no file watcher, so the large `Dataset/` folder is not watched.

## Installation

Streamlit and Plotly were added to the existing `.venv` with the lock file as a constraint, so the
tested ML stack (torch, anomalib, numpy, pandas, …) was not upgraded:

```powershell
.venv\Scripts\python -m pip install -r dashboard/requirements.txt -c requirements-lock.txt
```

A `pip freeze` before and after the install confirmed that only new packages were added.

## Pages

| Page | What it shows | Source |
|---|---|---|
| **Overview** | Project info, KPIs (completed categories only), AD1 status tiles, AD2 status, module status, milestones | all services |
| **Datasets** | Images, splits, labels, defect types, masks, lighting conditions, folder structure, thumbnails, license | `src.data.DatasetRegistry` over `Dataset/` |
| **Model Explorer** | The PatchCore configuration actually used, a pipeline diagram, and memory-bank size per category | `metadata.json`, `configs/` |
| **Experiment Analytics** | Image/Pixel AUROC, AUPRO, fit/coreset/inference time, memory bank, peak RAM, heatmap, correlation, with filters | `metadata.json`, `metrics.json`, `summary.csv` |
| **Experiment Tracking** | Status of all 15 categories, fingerprints, timestamps, checkpoints, logs, run events, failures, archived runs | `COMPLETE.json`, `run_status.jsonl`, `failures.jsonl`, `results/logs/` |
| **Category Analysis** | One category in depth: metrics, timings, RAM, saved figures (with an enlarge view), score distributions, per-image table | per-category folder |
| **Defect Analysis** | Image AUROC by defect type, AUPRO by defect size with region counts, score distributions, FP/FN at the stored threshold | `metrics.json`, `per_image.csv` |
| **Method Comparison** | PatchCore vs PatchCore+QARS vs PCV vs PCV+QARS; anything without results shows "pending" | results folders |
| **Resource Monitor** | Live CPU, RAM, disk and process stats (psutil); experiment and watchdog processes; CUDA status; historical watchdog logs | psutil, `results/logs/*_resources.csv` |
| **QARS** | Purpose, implementation status, planned components, a planned architecture diagram, and a results slot | `src/` docstrings, `configs/qars.yaml` |
| **PCV-PatchCore** | Definition status, a framework skeleton with the undefined parts marked as undefined, AD2 condition metadata, the baseline, ablation placeholders, open questions | `src/models/pcv_patchcore.py`, `docs/pcv_patchcore_open_questions.md` |

## Design system

The interface is monochrome. Colour appears only where it carries meaning, and is always paired with
an icon and a text label.

- **Tokens:** `components/theme.py` (mirrored by `:root` in `styles/custom.css` and by `.streamlit/config.toml`).
  - Page background #F5F5F5, surfaces #FFFFFF, text #111111 / #666666, borders #E5E5E5.
  - Restrained status colours: green #2F7D4F, amber #B07D1A, red #B23A3A.
- **Typography:** Inter, loaded through the Streamlit theme. Falls back to Segoe UI or the system sans-serif when offline.
- **Charts:** Plotly template `qars_mono` (`components/charts.py`).
  - White plot area, thin #EAEAEA grid, black first series.
  - At most three series per chart, told apart by tone *and* marker shape or line dash; low-support values are hatched.
  - Every chart is rendered with `theme=None`, so Streamlit does not override the template.
- **Diagrams:** `components/diagrams.py` is a small SVG engine.
  - Nodes sit on a (col, row) grid, all nodes in a diagram share one size, and text is wrapped to fit.
  - Arrows are routed orthogonally; edge labels sit on white plates, and the canvas widens instead of clipping them.
  - The legend is generated from the node states used.
  - `components/research_diagrams.py` defines the five project diagrams: PatchCore architecture,
    QARS (proposed), PCV-PatchCore (proposed, mechanism undefined), research workflow, and
    dataset-to-experiment pipeline. Run-dependent values (input size, feature grid, coreset ratio, k) come from `metadata.json`.
- **Shared components:**
  - `header.page_header` gives every page a breadcrumb, title, last-updated time and Refresh button.
  - Also shared: `header.section` / `header.kv`, `metric_cards.cards`, `status.badge` / `status.progress` / `status.status_strip`.

## Architecture

```
dashboard/
  app.py                 entry point: page config, CSS, st.navigation, sidebar
  config.py              every path, plus safe_path() (refuses paths outside project/dataset roots)
  state.py               cached loaders; cache keys include file signatures (mtime + size)
  components/            theme tokens, Plotly template + chart builders, SVG diagrams, cards, badges, tables, sidebar
  services/              pure Python, no Streamlit, unit-tested
    data_loader.py       safe CSV/JSON/YAML/JSONL/log readers that return (value, error) and never raise
    experiment_reader.py experiment discovery, status rules, per-category records
    metrics.py           aggregation over Completed rows, defect-type/size/confusion tables
    resource_reader.py   live psutil snapshot, watchdog-log parser (with gap detection), process finder
    dataset_reader.py    dataset statistics through the project's DatasetRegistry
    project_status.py    module status from src/ docstrings and AST, milestones
  views/                 one file per page (see table above)
  styles/custom.css      dark research-lab theme
  assets/logo.png
```

The page files live in `views/`, not `pages/`. A folder named `pages/` next to `app.py` triggers
Streamlit's legacy page auto-discovery. That clashes with the explicit `st.navigation` used here:
deep links would then run a page without the app's theme and sidebar.

## Data sources and status rules

- `results/patchcore/<experiment>/<benchmark>/<category>/` holds `COMPLETE.json`, `metadata.json`,
  `metrics.json`, `per_image.csv`, `config_resolved.yaml` and `figures/*.png`.
- Also read: `results/patchcore/<experiment>/summary.csv`, `run_status.jsonl` and `failures.jsonl`.
- Checkpoints in `checkpoints/patchcore/<experiment>/<benchmark>/<category>.pt` are only checked for
  existence; they are never opened.
- Logs come from `results/logs/<ad1|ad2>_<category>.log` and `…_resources.csv` (the RAM watchdog).
- Smoke and debug runs (names containing `SMOKE` or `DEBUG`) are excluded.

| Status | Rule |
|---|---|
| Completed | `COMPLETE.json`, `metadata.json` and `metrics.json` are all readable, and the marker and metadata fingerprints agree |
| Running | A live `run_patchcore.py` process (not `--max-images`) targets the experiment and category |
| Failed | The last run event is `failed`, or the marker exists but the results are corrupt or the fingerprints disagree |
| Unverified | Result files exist but there is no marker and no run record (for example, a pilot run from before markers existed) |
| Interrupted | A run started (start event or partial folder) but never completed, and is not running |
| Pending | Nothing exists for the category |

Only **Completed** rows feed aggregates. Pending categories are never treated as zero. Folders whose
names contain `__archived_` are listed separately and never aggregated.

## Live updates

- The sidebar's **Auto** toggle runs a small fragment every *N* seconds. The fragment compares a stat
  signature of the experiment's markers, metrics, logs and run events. When it changes (for example,
  when the next category writes its `COMPLETE.json`), the whole page re-renders.
- **Refresh data** clears all caches.
- The Resource Monitor has its own live refresh interval.

## Integrity and safety

- **Read-only.** No page writes, moves or deletes files. The dashboard never launches or stops
  experiments and never runs git.
- **No arbitrary filesystem browsing.** There is no path input, and every read goes through
  `config.safe_path`.
- **AD2 private tests.** `test_private*` images have label `None` and mask status `withheld`. They
  appear only as unlabeled and are excluded from evaluation.
- **QARS and PCV.** Their status is derived from the source tree. They will show as implemented only
  when their modules stop being placeholders. No reliability score or PCV result is ever invented.
- **Live vs historical.** Live machine values and historical run values are shown in separate,
  labelled sections.
- **Timings.** If a watchdog log has sampling gaps (machine suspended), the affected run's timings are
  flagged.

## Tests

```powershell
.venv\Scripts\python -m pytest tests/test_dashboard.py tests/test_dashboard_pages.py
```

- `tests/test_dashboard.py` covers CSV/JSON parsing, every status rule, completed-category detection,
  aggregation, missing metrics, checkpoints and logs, fingerprint extraction, change detection, the
  read-only guarantee, watchdog-log parsing with gaps, command-line parsing, AD2 private-test
  exclusion, module-status detection and path refusal.
- `tests/test_dashboard_pages.py` renders every page headlessly with Streamlit's AppTest.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `streamlit: command not found` | Activate `.venv`, or use `.venv\Scripts\python -m streamlit run dashboard/app.py` |
| Datasets page says it cannot index | Check `dataset_root` in `configs/dataset.yaml`, or set `QARS_DATASET_ROOT` |
| The first Datasets load takes ~10 s | Expected: it indexes about 7,000 files once, then caches the result for an hour |
| A new category does not appear | Make sure **Auto** is on, or click **Refresh data**. A category appears only after its `COMPLETE.json` is written |
| A category shows *Unverified* | Results exist without a completion marker (pilot output). This is intentional: it is excluded from aggregates |
| Code changes do not show | The file watcher is disabled; restart `streamlit run` |
| Port 8501 is busy | `streamlit run dashboard/app.py --server.port 8502` |
