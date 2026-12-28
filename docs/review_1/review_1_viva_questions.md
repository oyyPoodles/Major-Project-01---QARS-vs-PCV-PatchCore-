# Review 1: Viva questions

> Generated from repository evidence on 28 December 2026 by `docs/review_1/assets/build/build.py`. Chapter numbers refer to the Review 1 handbook PDF. A rebuild overwrites this file, so copy it before editing by hand.

## Viva questions and model answers

Practise these aloud. Good answers are short, honest and point to evidence. If you do not know, say: "We have not tested that. We would test it by ..."

### Problem and motivation

**Q1. What is your project in one sentence?**
We study how to make industrial visual anomaly detection more trustworthy, by scoring the reliability of each prediction (QARS) and by using process conditions (PCV), on top of a reproducible PatchCore baseline.

**Q2. What is an anomaly?**
Any deviation from the normal appearance of a product, such as a scratch, a missing part or contamination. We do not need to know its type in advance.

**Q3. Why not train a normal classifier with defect classes?**
Defects are rare and varied, and new kinds appear. A classifier learns only the defects it has seen. One-class methods learn normality, so unseen defects can still be detected.

**Q4. Who benefits from this work?**
Quality engineers. A reliability score would tell them which images need a second look instead of checking everything or trusting everything. This benefit is our goal, not yet a result.

**Q5. Why does the title say "versus"?**
Both approaches address unreliable inspection under changing conditions in different ways. We compare them, and also plan to test them together.

### Literature and research gap

**Q6. What is the research gap?**
In the work we reviewed, detection, calibration, rejection and lighting robustness are mostly treated separately. We did not find a study that uses image quality with prediction stability to rank the reliability of memory-bank anomaly predictions by review workload.

**Q7. How do you know nobody has done this?**
We cannot be certain. Our search was limited. We name the closest papers, [11], [12] and [13], and will continue the survey before claiming novelty in the article.

**Q8. Which methods did you consider as a baseline?**
PatchCore, PaDiM, SPADE and EfficientAD. PatchCore needs no gradient training, has an interpretable memory bank and is widely used as a reference.

**Q9. Is PatchCore the state of the art?**
No. It was published in 2022 and stronger methods exist. We chose it as a transparent and well-understood baseline. The research questions concern reliability, not a leaderboard position.

### PatchCore

**Q10. Explain PatchCore simply.**
It remembers small pieces of good images. A new image is suspicious if one of its pieces looks unlike everything remembered.

**Q11. Why use a network pretrained on ImageNet?**
It has already learned general edges, textures and shapes. These features transfer to industrial images well enough that we do not train the network.

**Q12. Why Wide ResNet-50-2?**
It is the main backbone of the original paper, so our set-up is comparable. We use the ImageNet-1k weights called `tv_in1k`, not timm's newer default.

**Q13. Why layer2 and layer3 and not the last layer?**
Early layers are too generic. The last layer has low resolution and is biased toward ImageNet classes. Middle layers balance detail and meaning.

**Q14. What is a patch feature?**
A vector of 1,536 numbers that describes a small image area and its neighbourhood. A 256x256 image gives 1,024 of them.

**Q15. What is the coreset and why is it needed?**
A small subset that still covers the variety of all patches. Bottle has 214,016 patches; we keep 21,401. This reduces memory and search time.

**Q16. Why greedy k-center rather than random sampling?**
It always adds the patch farthest from those selected, so rare normal appearances are kept. Random sampling favours common patches. The original paper reports that greedy coresets preserve performance better.

**Q17. How is the image score calculated?**
Take the largest patch distance and multiply it by a weight that depends on 9 neighbouring memory entries. The weight reduces the score if the nearest memory entry is itself in a dense, common region.

**Q18. How is a defect located?**
Patch distances are placed on the 32x32 grid, upsampled, smoothed and resized to the original image. High values mark suspicious areas.

**Q19. Did you write PatchCore from scratch?**
No. The core model is Anomalib 2.9.1. We wrote the data layer, streaming feature extraction, exact chunked coreset, evaluation, experiment protection, tests and dashboard.

**Q20. How does your version differ from the paper?**
We resize directly to 256x256 without the 224 centre crop, evaluate at original resolution, and use binned curves. We document these choices, so our numbers are not a strict reproduction of the paper's table.

### Datasets and metrics

**Q21. Why MVTec AD 1 and AD 2?**
AD 1 is the standard reference. AD 2 adds real lighting variation and much smaller defects, which match our research questions.

**Q22. Why only two AD 2 categories?**
Only can and sheet_metal are present locally. Results from two categories cannot be generalised to all eight, and we state that.

**Q23. How do you treat AD 2 private test sets?**
They have no public labels. Our code stores the label as unknown and refuses to compute metrics on them. Official results need the benchmark server.

**Q24. What does an image AUROC of 0.98 mean?**
A randomly chosen defective image scores higher than a randomly chosen normal image 98 % of the time. It is not 98 % accuracy.

**Q25. Why is pixel AUROC not enough?**
Most pixels are normal and large defects dominate. A method can miss small defects and still have a high value. AUPRO gives each defect region equal weight.

**Q26. Why AUPRO at 0.30 for AD 1 and 0.05 for AD 2?**
These are the limits used by the respective benchmarks. The stricter 0.05 matters when defects are tiny. The two values must never be compared directly.

**Q27. Did you use test data for tuning?**
Model settings were fixed in advance. The oracle F1 threshold uses test labels, so we mark it as optimistic and report it only for error analysis. AD 1 has no validation split.

### Results

**Q28. What are your main results?**
On 13 of 15 AD 1 categories: mean image AUROC 0.981, pixel AUROC 0.982 and AUPRO 0.931. These are partial, not final benchmark values.

**Q29. Why are toothbrush, pill and screw weak?**
Toothbrush has only 60 training and 12 normal test images, so one image has a large effect. Pill has fine cracks and colour variation. Screws appear in different rotations and have small thread damage. These explanations are plausible but not proven by experiments.

**Q30. Your screw result has 18 false alarms among 41 normal images. Is that acceptable?**
No, not for production. It occurs at the threshold that maximises F1 on test data, which favours finding all defects. It shows why a single threshold is not enough and why reliability deserves study.

**Q31. Why can detection be nearly perfect while localisation is weaker, as in tile?**
Detection needs one abnormal patch. Localisation needs the whole region outlined. Coarse 8-pixel cells and smoothing reduce precision at edges.

**Q32. Are small defects always harder?**
Not always. On average small regions have lower AUPRO (0.910 against 0.934 for medium), but for pill the small ones score best.

**Q33. Your MVTec AD 2 AUPRO is only 0.093. Did the baseline fail?**
It performs poorly in that pilot. The input is reduced 16.5 times in width, and median defects cover about 0.015 % of the image. Leading methods are also much weaker on AD 2 than on AD 1 [4]. The run is unverified and must be repeated, together with the higher-resolution set-up.

**Q34. Did unseen lighting reduce performance?**
Our pilot does not show that. Image AUROC was 0.70 under regular light and 0.80 over unseen lights, with four normal scenes each. Scores did shift upward. We need more data before drawing a conclusion.

**Q35. Are the results statistically reliable?**
They are repeatable, but we used one seed and have no confidence intervals. Bootstrap intervals and more seeds are planned in Epic 5.

### QARS

**Q36. What is QARS?**
A proposed score that estimates how far a prediction can be trusted, based on image quality and on how stable the anomaly score is under small changes.

**Q37. Is QARS implemented?**
No. The design is in `configs/qars.yaml`, and the five modules are placeholders. We show no QARS results.

**Q38. Why is the anomaly score not already a confidence?**
It measures distance from normal examples. A blurred normal image can be far away and still normal. The score says how unusual, not how certain.

**Q39. Is the QARS score a probability?**
No. It would become one only after calibration and a test of that calibration. Until then it is a ranking score.

**Q40. How will you prove that QARS helps?**
With risk-coverage curves. We send the least reliable 5, 10, 20 and 30 % to review and measure the errors left. It must beat random selection and distance-to-threshold selection.

**Q41. How will you choose the weights?**
This is open. AD 1 has no validation set and AD 2 validation has no defects. Options are equal weights, synthetic degradation or a separate labelled split. The rule will be fixed before testing.

**Q42. What if QARS does not work?**
Then we report that. A carefully tested negative result tells us that image quality and stability do not predict these errors. We would analyse which part failed by ablation.

**Q43. Running eight perturbed copies makes inference much slower. Is it practical?**
On this CPU, one image takes about 1.0 s, so eight more would add roughly 8 s if done one by one. That is a real cost. Possible answers are a GPU, fewer copies, or checking only uncertain images.

### PCV

**Q44. What is PCV-PatchCore?**
A research objective: use information about the process condition during detection. The mechanism has not been selected, so there is no architecture to present yet.

**Q45. Is lighting a process condition?**
It is an image-acquisition condition. It is the only one available in our data. It does not represent temperature, speed or machine settings, and we do not claim that it does.

**Q46. How can PCV be trained if AD 2 training images have only regular lighting?**
That is a key problem. It would need synthetic lighting changes or another data source, declared openly. Using test images is not allowed.

**Q47. How do QARS and PCV differ?**
QARS judges a prediction after it is made. PCV changes how the prediction is made. They can be used separately or together.

### Implementation, testing and resources

**Q48. How do you guarantee reproducibility?**
Fixed seed 42, pinned library versions, a hash of every setting that affects results, saved configuration, and a completion marker. Running bottle again with a different coreset implementation gave identical metrics.

**Q49. How did you make the coreset faster without changing results?**
We compute distances in blocks that fit the processor cache. The numbers are the same as in Anomalib, and tests compare selected indices bit by bit. Coreset time on bottle fell from 1,359 s to 704 s.

**Q50. Why CPU only? Is that a weakness?**
It is the hardware we have: an i7-1255U with 16 GB RAM. It limits speed and high-resolution runs, not correctness. A Colab path is prepared, but no GPU result exists.

**Q51. How long does an experiment take?**
From under 2 to 30 minutes to fit a category, plus about 1 s for each test image. One metal_nut run took longer because the laptop was suspended.

**Q52. What did you test?**
148 automated tests: data parsing, preprocessing, coreset equality, scoring, metrics against exact references, result protection and all dashboard pages. 147 passed and one was skipped because it needs a GPU.

**Q53. How do we know the dashboard numbers are real?**
The dashboard only reads result files. It includes a category in averages only if its completion marker and hash are valid. A test verifies that it never writes to them.

**Q54. What happens if an experiment crashes?**
There is no completion marker, so it is never reported. At the next start its folder is archived, not deleted.

**Q55. Can the system be used in a factory today?**
No. It is a research prototype. It has no calibrated threshold, takes about one second per image on this CPU, and has not been tested on a real line.

### Readiness, novelty and ethics

**Q56. What is your actual contribution so far?**
A tested and reproducible baseline with a detailed error analysis, and a testable research design. The main scientific contribution, QARS and PCV, is still to be demonstrated.

**Q57. You only reproduced an existing method. How can you claim RRL 4?**
RRL 4 asks for one or two objectives implemented and demonstrated with early results and tests. Our first objective is the baseline, and it meets that. We claim RRL 4 for that objective only and state clearly that QARS and PCV are not at that level.

**Q58. Why is it not RRL 5?**
RRL 5 needs complete experiments on the full datasets. Two AD 1 categories, valid AD 2 runs and both proposed methods are missing.

**Q59. How will you measure sustainability?**
We plan to use CodeCarbon to log energy and estimated emissions for each run. [Add the date and values of your test run. If it is not done, say so.]

**Q60. What are the licence and ethical limits?**
Both datasets are licensed for non-commercial use (CC BY-NC-SA 4.0). They show products, not people. The main ethical risk is over-trusting the system, which is why we report errors and keep a human reviewer in the design.

**Q61. Did you use AI assistance?**
Answer truthfully and follow the university's policy. AI tools helped prepare this handbook. You must understand and be able to defend every statement in it.

**Q62. What will you do in Sprint 2?**
Complete the baseline on both datasets, settle the two open decisions, implement degradation experiments and build a first version of QARS.
