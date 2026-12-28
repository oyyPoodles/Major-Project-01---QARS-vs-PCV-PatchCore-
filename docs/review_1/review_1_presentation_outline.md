# Review 1: Presentation outline and demonstration script

> Generated from repository evidence on 28 December 2026 by `docs/review_1/assets/build/build.py`. Chapter numbers refer to the Review 1 handbook PDF. A rebuild overwrites this file, so copy it before editing by hand.

## Review 1 presentation plan

The order below is the **official order**. The total is 20 minutes including the demonstration.

**Table: Slide plan with timing**

| # | Official item | Time | Slide content and visual |
|---|---|---|---|
| 1 | Title, team, supervisor | 0:30 | Title, names, register numbers, date |
| 2 | Recap of problem and objectives | 2:00 | One bottle image with mask; research gap in three lines; five objectives |
| 3 | Epics and product backlog | 1:30 | Epic dependency map; Planner screenshot |
| 4 | Sprint 1 plan | 1:00 | Task table with owners |
| 5 | Daily scrum summary | 0:45 | Real stand-up count and one solved blocker |
| 6 | Architecture document | 2:30 | HLD-2 layers; HLD-3 pipeline; alternatives table |
| 7 | Functional document | 1:00 | Module list: implemented and proposed |
| 8 | Demonstration | 4:00 | Live dashboard |
| 9 | Test cases and results | 2:45 | Test count; metric chart; weakest defects |
| 10 | Retrospective and Sprint 2 | 1:15 | Three lessons, three next actions |
| 11 | RRL declaration | 1:00 | Evidence table; "RRL 4 for Objective 1 only" |
| 12 | Article and sustainability | 1:00 | Article title and status; tool and test log |
| | **Total** | **19:15** | 45 seconds in reserve |

### Speaker notes

#### 1. Title (0:30)
> **Say:** "Good morning. Our project studies when an automatic visual inspection system can be trusted. We are [names], supervised by [name]."

**Emphasise:** the word *trusted*. **Show:** the title slide only.

#### 2. Problem and objectives (2:00)
> **Say:** "Factories have many good images and few defect images. So we learn what normal looks like and flag what differs. Two problems remain. The detector does not tell us when it may be wrong, and conditions such as lighting change. QARS addresses the first. PCV addresses the second. Before either, we need a reliable baseline."

**Emphasise:** an anomaly score is not a reliability score. **Show:** a good bottle, a broken bottle and its mask.

#### 3. Epics and backlog (1:30)
> **Say:** "Five objectives became five epics. Epic 1 is the foundation. Epics 2 and 3 build QARS. Epic 4 is blocked until its definition is approved. Every story has acceptance criteria that can be tested."

**Emphasise:** you know what is blocked and why. **Show:** the epic map and Planner board.

#### 4. Sprint 1 plan (1:00)
> **Say:** "Sprint 1 selected only Epic 1 for implementation. QARS and PCV were design work."

**Emphasise:** deliberate scope. **Show:** tasks with real owners.

#### 5. Daily scrum (0:45)
> **Say, only if true:** "We recorded [number] stand-ups in OneNote. One example: the run queue refused to start because the laptop was on battery. We connected power and it passed."

**Emphasise:** a real blocker and its solution. If early stand-ups were not recorded, say so.

#### 6. Architecture (2:30)
> **Say:** "Solid boxes exist, dashed boxes are proposed and hatched boxes are undefined. An image becomes 1,024 patch features. A coreset keeps the most varied 10 %. The distance to the nearest normal patch gives the score. We chose PatchCore over PaDiM, SPADE and EfficientAD because its memory bank is explainable and needs no gradient training."

**Emphasise:** alternatives and reasons, which the rubric rewards. **Show:** HLD-2, then HLD-3.

#### 7. Functional document (1:00)
> **Say:** "Nine modules are implemented and tested. Six are specified but not implemented. For each we document purpose, input, processing, output, dependencies and verification."

**Show:** a one-line list of modules F1 to F15.

#### 8. Demonstration (4:00)
Follow the script in Chapter 17. One person speaks while another operates.

#### 9. Tests and results (2:45)
> **Say:** "147 automated tests pass and one is skipped because we have no GPU. Over 13 completed categories, mean image AUROC is 0.981. Toothbrush, pill and screw are the weakest. Localising small defects is harder on average, but pill is an exception. Our single MVTec AD 2 pilot is unverified, so we do not present it as a result."

**Emphasise:** "13 of 15" every time you say the average. **Show:** the metric chart and weakest defect types.

#### 10. Retrospective (1:15)
> **Say:** "Protecting our results went well. Completing the benchmark did not. We learned to verify speed-ups for identical output. In Sprint 2 we complete the baseline, start degradation experiments and build the first QARS version."

#### 11. RRL (1:00)
> **Say:** "We declare RRL 4 for our first objective: it is implemented, demonstrated, tested and has early results. QARS is at design level. PCV is not yet defined. We do not claim RRL 5, because the full experiments are not complete."

#### 12. Article and sustainability (1:00)
> **Say:** "The first article draft is ready in IEEE section order. [Tool name] is installed and one test run was logged on [date]."

Do not say the second sentence until it is true.

![Project workflow on the Overview page, suitable for the closing slide: it separates completed steps from planned ones.](assets/screenshots/04_overview_workflow.png)

### Two-minute explanation for a non-specialist

> **Say:** "Imagine you check bottles in a factory. You have seen thousands of good bottles. When a chipped one appears, you notice at once, although nobody showed you that exact chip before. Our computer works the same way. We show it only good products. It cuts every picture into small pieces and remembers what good pieces look like. When a new picture arrives, it compares each piece with its memory. If a piece looks like nothing it knows, it raises an alarm and shows where.
>
> This method exists already; it is called PatchCore. We built it carefully and tested it on 13 kinds of products. On most it works very well. On some, such as pills with fine cracks, it makes mistakes.
>
> Our research asks two new questions. First: can the system know when it is unsure? If a photo is blurred, a careful inspector would look again. We call this idea QARS. Second: can the system take working conditions into account, such as different lighting? We call that PCV. So far we have finished most of the foundation. QARS is designed but not built, and PCV is still being defined. We have not yet shown that either idea works, and that is the job of the next sprints."

### Five-minute technical explanation

> **Say:** "The task is one-class anomaly detection and localisation. We train on normal images only and evaluate at image level with AUROC, and at pixel level with AUROC and AUPRO.
>
> The baseline is PatchCore. The backbone is a Wide ResNet-50-2 pretrained on ImageNet and kept frozen. We take layer2 and layer3, average over 3-by-3 neighbourhoods, upsample layer3 to the layer2 grid and concatenate. At 256-by-256 input this gives 1,024 patch vectors of 1,536 dimensions for each image.
>
> Bottle has 209 training images, so 214,016 vectors. Greedy k-center selection keeps 10 %. At test time every patch gets its Euclidean distance to the nearest memory entry. The image score is the largest patch distance, re-weighted by its 9 nearest memory neighbours. The map is upsampled and smoothed with sigma 4, then evaluated at the original resolution.
>
> Reproducibility was a design goal. All settings that affect results are hashed, seed 42 controls Python, NumPy and PyTorch, and a completion marker is written last. Our chunked coreset selects bitwise identical patches to Anomalib and halves coreset time on bottle.
>
> On 13 of 15 categories the mean image AUROC is 0.981, pixel AUROC 0.982 and AUPRO at 0.30 0.931. Pill, screw and toothbrush are weakest at image level. About 19 % of test images have scores in the overlap between normal and defective images, and more than half of those are pill and screw.
>
> QARS proposes a reliability function from image quality and prediction stability over eight perturbations. We will evaluate it with risk-coverage curves against random review and distance-to-threshold review. An open problem is fitting fusion weights without test labels, since AD 2 validation data is normal-only.
>
> PCV proposes conditioning on process information. The condition variable, the mechanism and the source of conditioned normal data are undecided. Our AD 2 pilot showed a score shift under new lighting but no drop in AUROC, with only four normal scenes per light. So the first step is to measure whether the problem exists at a useful size."

### What is the novelty in our project?

**Table: What is and is not ours**

| Category | Content | How to say it |
|---|---|---|
| Existing work | PatchCore, coreset selection, Wide ResNet, MVTec datasets, AUROC, AUPRO, Anomalib, selective prediction, calibration | "We build on..." |
| Our engineering contribution | Exact memory-efficient coreset, protected and hashed experiment records, strict separation of benchmarks, dashboard | "We implemented..." This supports the research; it is not the scientific novelty |
| Our evaluation contribution (partial) | Error analysis by defect type and size on 13 categories | "We observed..." |
| Proposed contribution: QARS | Image quality and stability combined to rank the reliability of memory-bank predictions, judged by remaining error at a review budget | "We propose and will test..." |
| Proposed contribution: PCV | Process-conditioned detection for unseen conditions | "We aim to define and test..." |
| Not yet validated | Every claim that QARS or PCV improves anything | "We have no evidence yet" |

**Closest existing work, to be named openly:** Choi [12] recalibrates thresholds under lighting change without labels. Khan and Krawczyk [13] calibrate anomaly scores. Cao et al. [11] address distribution shift. QARS differs in intent: it ranks single predictions using image quality and stability instead of moving a threshold or rescaling scores. Whether that difference is useful is an experimental question.

> **One-sentence answer.** "The baseline is not our novelty; our proposed novelty is to estimate, from image quality and prediction stability, which anomaly decisions deserve human review, and to study whether process conditions can make detection more robust. Neither has been validated yet."

## Demonstration guide

The demonstration lasts **4 minutes** inside the 20-minute presentation. It shows Epic 1 working. Nothing expensive is run.

### Before the review

**Table: Demonstration checklist**

| # | Check | How |
|---|---|---|
| 1 | Laptop charged and on mains power, sleep disabled | Windows power settings |
| 2 | Project opens and environment works | `.venv\Scripts\python scripts/check_environment.py` |
| 3 | Dashboard loads all 11 pages once, so caches are warm | Open each page 10 minutes before |
| 4 | No experiment is running | Resource Monitor page |
| 5 | Browser zoom suits the projector | 90 to 110 % |
| 6 | Offline fallback ready | This PDF open; `docs/review_1/assets/screenshots/` |
| 7 | One quick test run rehearsed | Command in step 3 below |

### Eleven steps

1. **Open the project.** In PowerShell:
```powershell
cd "F:\Projects !!\QARS vs PCV Major Project-01"
```
2. **Activate the environment and start the dashboard** (do this before you enter the room):
```powershell
.venv\Scripts\activate
python -m streamlit run dashboard/app.py
```
3. **Prove that the code is live**, in a second PowerShell window opened in the same folder:
```powershell
.venv\Scripts\python -m pytest tests/test_coreset.py tests/test_metrics.py -q
```
4. **Show dataset status:** Datasets page. Point to separate benchmarks and withheld labels.
5. **Show architecture:** Model Explorer page. Follow the arrows from image to memory bank.
6. **Explain the baseline:** use the memory bank block and the bottle example from Chapter 2.
7. **Open results:** Experiment Analytics page. Name one strong and one weak category.
8. **Show an anomaly map:** Category Analysis, choose `pill`. Show input, map, overlay and errors.
9. **Show experiment status:** Experiment Tracking. Say aloud that zipper and hazelnut are not complete.
10. **Explain limitations:** Defect Analysis shows errors and the oracle-threshold warning.
11. **Show the next stage:** QARS page (0 of 5 implemented), then PCV page (undefined).

![Category Analysis page: score distribution for pill. The overlap of the two groups is the visual argument for studying reliability.](assets/screenshots/16_category_pill_scores.png)

### Four-minute script

**Table: Demonstration script**

| Time | Page | What to say |
|---|---|---|
| 0:00-0:30 | Overview | "This dashboard reads saved results only. 13 of 15 categories are complete. Nothing here is typed by hand." |
| 0:30-1:00 | Datasets | "Training uses normal images only. Labels of the private AD 2 sets are withheld, so we never score them." |
| 1:00-1:40 | Model Explorer | "Each image becomes 1,024 patches. We keep a 10 % coreset of normal patches and measure the distance to the nearest one." |
| 1:40-2:40 | Category Analysis, pill | "Here is a defect, the anomaly map and the ground truth. Pill cracks are our weakest type, at 0.83." |
| 2:40-3:10 | Experiment Tracking | "zipper was interrupted and hazelnut has not run. All completed runs share one configuration hash." |
| 3:10-4:00 | QARS, then PCV | "These are proposals. QARS has a design. PCV still needs a formal definition. We claim no results for either." |

### If something fails

- **Dashboard does not start:** try another port with `--server.port 8502`. If that fails, use the screenshots.
- **Port is busy:** another copy is already running; open `http://localhost:8501`.
- **Panel asks for a live experiment:** run the bottle command from Chapter 10. It shows the completion guard. Explain that a real fit takes about 13 minutes on this laptop.
- **Panel asks for a new image:** say that a page for uploading single images has not been built.

![Resource Monitor: live machine status on 28 December 2026. No experiment was running.](assets/screenshots/22_resources_live.png)
