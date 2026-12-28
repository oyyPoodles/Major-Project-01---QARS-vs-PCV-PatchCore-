# Review 1: Epics, product backlog and Sprint 1 plan

> Generated from repository evidence on 28 December 2026 by `docs/review_1/assets/build/build.py`. Chapter numbers refer to the Review 1 handbook PDF. A rebuild overwrites this file, so copy it before editing by hand.

## Deliverable 1: Research objectives as epics

Each research objective becomes one epic. The status column is strict: "implemented" is used only for working, tested code with saved results.

> **Check against Review 0.** The Review 0 objectives are not in the repository. Compare these epics with what you submitted, and tell the panel about any change.

![Epic dependency map.](assets/diagrams/epic_map.png)

### Epic 1: Reproducible PatchCore baseline and benchmark evaluation

**Table: Epic E1**

| Field | Content |
|---|---|
| Objective | Build a reproducible PatchCore baseline and evaluate it on MVTec AD 1 and the available AD 2 categories |
| Motivation | Without a trusted baseline, no later improvement can be measured |
| Expected outcome | Per-category metrics, saved models, documented protocol, dashboard |
| Success criteria | 15 of 15 AD 1 categories with `COMPLETE.json` and one configuration hash; can and sheet_metal completed under the AD 2 protocol; all tests pass; a repeated run gives identical metrics |
| Status | **Implemented, evaluation in progress.** 13 of 15 AD 1 categories; repeatability shown on bottle; AD 2 has one unverified pilot |
| Dependencies | Datasets, ImageNet weights |

### Epic 2: Image-quality degradation and detection robustness

**Table: Epic E2**

| Field | Content |
|---|---|
| Objective | Measure how controlled image degradation changes PatchCore scores and metrics |
| Motivation | QARS assumes that poor image quality causes unreliable predictions; this must be tested first |
| Expected outcome | Metric-versus-severity curves for noise, blur, brightness, contrast and JPEG compression |
| Success criteria | At least 3 severities for each of 5 degradations on at least 3 categories; severity 0 reproduces the baseline exactly; real AD 2 lighting reported separately from synthetic changes |
| Status | **Planned.** Severities are listed in `configs/degradation.yaml`; the code is a placeholder |
| Dependencies | E1 memory banks |

### Epic 3: Quality-Aware Reliability Scoring (QARS)

**Table: Epic E3**

| Field | Content |
|---|---|
| Objective | Estimate the reliability of each prediction and route unreliable ones to human review |
| Motivation | A detector gives no warning when its own decision is doubtful |
| Expected outcome | Reliability score, risk-coverage curves, error rate at fixed review budgets |
| Success criteria | At a 10 % and a 20 % review budget, lower remaining error than (a) random review and (b) distance-to-threshold review, with confidence intervals; calibration measured before any probability claim |
| Status | **Planned.** Design in `configs/qars.yaml`; 0 of 5 modules implemented |
| Dependencies | E1 outputs, E2 findings, decision on weight fitting |

### Epic 4: Process-Conditioned Visual Anomaly Detection (PCV-PatchCore)

**Table: Epic E4**

| Field | Content |
|---|---|
| Objective | Define and test a detector that uses process-condition information to stay robust under unseen conditions |
| Motivation | Real lines change lighting and settings; a single model of normality may not transfer |
| Expected outcome | Approved formal definition first, then an implementation and a fair comparison |
| Success criteria | Five open questions answered and approved; same backbone, coreset ratio and input size as the baseline; AUPRO@0.05 reported per lighting condition |
| Status | **Not defined.** Interface only |
| Dependencies | E1 on AD 2; supervisor decision; source of non-regular normal images |

### Epic 5: Comparative evaluation, ablation and validation

**Table: Epic E5**

| Field | Content |
|---|---|
| Objective | Compare PatchCore, PatchCore + QARS, PCV and PCV + QARS under one protocol |
| Motivation | Only a controlled comparison can support or reject the hypotheses |
| Expected outcome | Comparison tables, ablations, statistical tests, final article |
| Success criteria | Same data and seeds for all arms; at least 3 seeds where randomness matters; each QARS part removed in turn; uncertainty reported |
| Status | **Not started.** The Method Comparison page is ready and shows "pending" |
| Dependencies | E1 to E4 |

![Method Comparison page. Only the PatchCore row has values; proposed methods are shown as pending.](assets/screenshots/21_comparison.png)

## Deliverable 2: Product backlog

Priority uses Must, Should and Could. Effort is in story points (1 = about half a day, 2 = one day, 3 = two days, 5 = three to four days, 8 = more than a week). **These estimates are proposals**; the team should agree on them. "Done" is used only where evidence exists in the repository.

### Epic 1 stories: baseline

**Table: Backlog, Epic 1**

| ID | User story | Acceptance criteria | Priority | Effort | Needs | Status |
|---|---|---|---|---|---|---|
| E1-S1 | As a researcher, I want to index and verify both datasets, so that corrupt or missing files cannot affect results | All images decode; mask count equals defective count; report saved | Must | 3 | none | Done |
| E1-S2 | As a researcher, I want private test images marked as unlabeled, so that they are never counted as normal | `label=None`; a run with unlabeled test images aborts; tests pass | Must | 2 | E1-S1 | Done |
| E1-S3 | As a researcher, I want a PatchCore model with a saved memory bank, so that I can score images | Fit, save, load and predict tests pass; seed 42 gives the same bank twice | Must | 5 | E1-S1 | Done |
| E1-S4 | As a researcher, I want verified metrics, so that results can be compared with literature | AUROC agrees with scikit-learn; AUPRO agrees with an exact reference | Must | 5 | E1-S1 | Done |
| E1-S5 | As a researcher, I want completed runs protected, so that results are never overwritten or mixed | Marker written last; a different configuration hash is refused | Must | 3 | E1-S3 | Done |
| E1-S6 | As a researcher, I want an exact but faster coreset on CPU, so that the benchmark is feasible on a laptop | Selected indices bitwise identical to Anomalib; time reduced | Should | 3 | E1-S3 | Done |
| E1-S7 | As a researcher, I want all 15 AD 1 categories evaluated, so that I can report the full benchmark | 15 valid markers with one hash | Must | 5 | E1-S5 | 13 of 15 |
| E1-S8 | As a researcher, I want both AD 2 categories evaluated at 256x256, so that lighting change is covered | 2 valid markers; metrics per lighting condition | Must | 3 | E1-S5 | Pilot only |
| E1-S9 | As a researcher, I want to compare 256, 512 and tiled inputs, so that I know how resolution affects small defects | Same candidate budget; AUPRO by defect size for each input | Should | 8 | E1-S8 | To do |
| E1-S10 | As a researcher, I want a read-only dashboard, so that results can be inspected and shown | Every page renders; no page writes files | Should | 5 | E1-S5 | Done |

### Epic 2 stories: degradation

**Table: Backlog, Epic 2**

| ID | User story | Acceptance criteria | Priority | Effort | Needs | Status |
|---|---|---|---|---|---|---|
| E2-S1 | As a researcher, I want seeded degradation functions, so that I can control image quality | Same seed gives the same image; severity 0 returns the input | Must | 3 | E1-S3 | To do |
| E2-S2 | As a researcher, I want to evaluate saved banks on degraded images, so that no refit is needed | Training data untouched; results in a separate experiment folder | Must | 3 | E2-S1 | To do |
| E2-S3 | As a researcher, I want metric-versus-severity curves, so that I can see which degradation matters | 5 types, 3 severities, 3 or more categories | Must | 5 | E2-S2 | To do |
| E2-S4 | As a researcher, I want real lighting change reported separately, so that synthetic and real effects are not mixed | Two separate tables | Should | 2 | E1-S8 | To do |

### Epic 3 stories: QARS

**Table: Backlog, Epic 3**

| ID | User story | Acceptance criteria | Priority | Effort | Needs | Status |
|---|---|---|---|---|---|---|
| E3-S1 | As a researcher, I want five quality indicators per image, so that poor images can be recognised | Sharpness falls with blur; clipping rises with overexposure; unit tests | Must | 3 | E2-S1 | To do |
| E3-S2 | As a researcher, I want a stability measure from 8 perturbed copies, so that unsteady predictions are visible | Identical copies give zero variation; runtime recorded | Must | 5 | E1-S3 | To do |
| E3-S3 | As a researcher, I want a rule for fitting weights without test labels, so that the evaluation is fair | Written decision approved by the supervisor | Must | 2 | none | Blocked: decision |
| E3-S4 | As a researcher, I want a fused reliability score, so that predictions can be ranked by trust | Score for each image; documented as uncalibrated | Must | 3 | E3-S1, S2, S3 | To do |
| E3-S5 | As a researcher, I want risk-coverage curves and simple baselines, so that the benefit can be judged | Random and distance-to-threshold baselines included | Must | 3 | E3-S4 | To do |
| E3-S6 | As a researcher, I want calibration measured, so that I know whether the score is a probability | ECE and reliability diagram on held-out data | Should | 3 | E3-S4 | To do |

### Epic 4 stories: PCV

**Table: Backlog, Epic 4**

| ID | User story | Acceptance criteria | Priority | Effort | Needs | Status |
|---|---|---|---|---|---|---|
| E4-S1 | As a researcher, I want a formal definition of PCV, so that it can be implemented and falsified | Five open questions answered; supervisor approval recorded | Must | 5 | none | Blocked: decision |
| E4-S2 | As a researcher, I want per-condition baseline errors, so that I know whether conditioning is needed | Score shift and AUPRO for each lighting condition, both categories | Must | 3 | E1-S8 | Pilot only |
| E4-S3 | As a researcher, I want a declared source of non-regular normal images, so that conditioning can be trained | Source and licence written down; no test images used | Must | 3 | E4-S1 | To do |
| E4-S4 | As a researcher, I want PCV behind the existing interface, so that the same runner evaluates it | `fit` and `predict` accept conditions; tests pass | Should | 8 | E4-S1, S3 | To do |

### Epic 5 stories: comparison

**Table: Backlog, Epic 5**

| ID | User story | Acceptance criteria | Priority | Effort | Needs | Status |
|---|---|---|---|---|---|---|
| E5-S1 | As a researcher, I want a four-arm comparison, so that both ideas are judged fairly | Same splits, seeds and metrics | Must | 5 | E3, E4 | To do |
| E5-S2 | As a researcher, I want ablations, so that I know which part helps | Quality only, stability only, both | Must | 3 | E3-S5 | To do |
| E5-S3 | As a researcher, I want uncertainty estimates, so that small differences are not over-read | Bootstrap intervals over scenes | Must | 3 | E5-S1 | To do |
| E5-S4 | As a researcher, I want energy and emissions recorded, so that cost is reported with accuracy | Test log for Review 1; baseline for Review 2 | Must | 2 | none | To do |

### Moving the backlog to Microsoft Planner

1. Create a plan named "QARS vs PCV - Major Project".
2. Create one **bucket per epic** (E1 to E5) and, for the board view, use Progress for Not started, In progress and Completed.
3. Create one **task per story**. Title: `E1-S7 Evaluate all 15 AD 1 categories`.
4. Put the user story in **Notes** and each acceptance criterion in the **Checklist**.
5. Map Must, Should and Could to **Priority** Urgent, Important and Medium. Add effort as a label.
6. Assign real owners, set start and due dates, then export or screenshot the board for submission.

## Deliverable 3: Sprint 1 plan

> **Origin of this plan.** No Sprint 1 plan was found in the repository. This one is reconstructed from Git history, experiment logs and remaining work. Owners are blank because no assignment record exists. The team must confirm it.

**Table: Sprint 1 summary**

| Field | Content |
|---|---|
| Sprint objective | Deliver a reproducible, tested PatchCore baseline with preliminary results, and complete the methodology for QARS and PCV |
| Selected epics | **E1** (implementation). Design work only for E3 and E4 |
| Out of scope | Implementing degradation, QARS or PCV |
| First repository evidence | 23 December 2026 (the official sprint start date is not recorded) |
| Sprint end | Review 1, 9 January 2027 |
| Sprint goal met when | Demo runs, tests pass, all Review 1 documents submitted |

**Table: Sprint 1 task list, ready for Planner**

| Task | Description | Completion criterion | Owner | Date | Status |
|---|---|---|---|---|---|
| T1 | Dataset adapters, registry and inspection (E1-S1, S2) | Inspection report without issues | [name] | 23 Dec | Done |
| T2 | PatchCore wrapper and metrics (E1-S3, S4) | Unit tests pass | [name] | 23-25 Dec | Done |
| T3 | Protected runner, checkpoints, hash (E1-S5) | Overwrite and mixing tests pass | [name] | 25 Dec | Done |
| T4 | Exact CPU coreset and profiling (E1-S6) | Bottle run bitwise equal to pilot | [name] | 25 Dec | Done |
| T5 | AD 1 runs, 13 categories (E1-S7) | 13 valid markers | [name] | 25-26 Dec | Done |
| T6 | Dashboard (E1-S10) | 11 pages render without error | [name] | 26 Dec | Done |
| T7 | Architecture, functional and test documents | Reviewed by the team | [name] | 28-31 Dec | Drafted |
| T8 | Create Planner board and OneNote log | All stories entered with owners | [name] | 29 Dec | To do |
| T9 | Run zipper, then hazelnut (E1-S7) | 15 valid markers; needs lead approval | [name] | 29-30 Dec | To do |
| T10 | Run AD 2 sheet_metal and can at 256x256 (E1-S8) | 2 valid markers; needs lead approval | [name] | 31 Dec-2 Jan | To do |
| T11 | Install carbon tool, log one test (E5-S4) | Test log with energy and emissions | [name] | 30 Dec | To do |
| T12 | Decide PCV definition and QARS weight rule (E4-S1, E3-S3) | Written decisions from supervisor meeting | [name] | by 5 Jan | To do |
| T13 | Move article draft to IEEE template | Two-column draft, references checked | [name] | 2-5 Jan | To do |
| T14 | Slides, rehearsal, submission pack | Two timed rehearsals under 20 min | [name] | 5-8 Jan | To do |

Tasks T9 and T10 depend on T3 and T4. T13 depends on T9 and T10 for final numbers. T14 depends on all others. If time is short, protect T8, T11 and T14, because these are required submissions.

## Deliverable 4: Daily scrum reports

> **Missing records.** No stand-up notes were found. The table below is **development activity**, taken from Git and experiment logs. It is not a scrum report, does not prove a meeting took place, and does not show who attended.

**Table: Dated activity evidence**

| Date | What the records show | Source |
|---|---|---|
| Wed 23 Dec | Prototype and second version committed; both datasets inspected; AD 2 sheet_metal pilot finished 22:39 | Commits 9a85e71, b2ea513; `results/dataset_inspection/` |
| Thu 24 Dec | No commit; source files edited late evening | File dates |
| Fri 25 Dec | Three commits; CPU profiling; bottle, cable, capsule, carpet, grid, leather and metal_nut completed | ab7cf9b, eb2ece7, d5ffc69; `run_status.jsonl` |
| Sat 26 Dec | Five dashboard commits; pill, screw, tile, toothbrush, transistor and wood completed; one gate failure on battery power; zipper stopped by user | dbb5ba8 to 41f2e9c; `queue.jsonl` |
| Sun 27 Dec | No records found | none |
| Mon 28 Dec | Full test suite run (147 passed, 1 skipped); dashboard captured; this handbook prepared | `assets/test_evidence/` |

### Example built from real evidence

**Table: How a truthful entry for 26 December could look; the team must confirm it**

| Field | Entry |
|---|---|
| Completed | Six AD 1 categories, pill to wood; dashboard pages committed |
| Next | Run zipper and hazelnut |
| Blocker | Queue refused to start transistor at 18:56: laptop on battery |
| Resolution | Power connected; gate passed at 20:27 and the run completed at 20:47 |
| Evidence | `results/logs/queue.jsonl`, `run_status.jsonl` |

### Template for each working day

**Table: Daily scrum template, one block per member**

| Field | Fill in |
|---|---|
| Date and time | [date, start time, duration] |
| Members present | [names] |
| Member | [name] |
| What I completed | [task ID and result] |
| What I will do next | [task ID] |
| Blockers | [or "none"] |
| Resolution and owner | [who will fix it, by when] |
| Evidence or experiment | [commit, folder, log or screenshot] |

### Recording in Planner and OneNote

1. In the Teams channel or group that owns the plan, open the shared OneNote notebook and add a section "Sprint 1 - Daily Scrum".
2. Add one page per working day, named `2026-12-29 Daily scrum`, and paste the template.
3. In each Planner task, add the link to the OneNote page as an attachment or comment.
4. Update task progress during the stand-up, not at the end of the sprint.
5. For past days, write "No stand-up recorded" and list activity evidence. **Do not back-date meetings.**
6. Add a weekly page for the supervisor meeting, which the instructions require every week without fail.
