# Notebook 36 onward: design draft (not yet a pre-registration)

Status: DRAFT, 2026-12-26. Becomes `preregistration/PREREG_37.md` once the open choices below are fixed; that file is committed, and its hash pasted into notebook 37, before any run.

## What notebook 35 changed

- The draft's accuracy wins came from one artefact: sliding retraining predicted the first drift window with a model trained on a benign-only window (recall 0 there). Without that window budgeted policies beat sliding in 0/12 cells, and sliding beats the frozen detector on recall in 12/12, so the "sign flip" was the same artefact.
- Warm-up breadth also changed the evaluation stream (attack prevalence 85.5 / 77.3 / 53.5%, 25 / 16 / 8 drift windows).
- What is left is label efficiency: recall 0.96-0.99 with 250-5,000 labels against 0.99-0.998 with 85,000-170,000.

## Question

At a fixed label budget, how close does a budgeted retraining policy get to full-label retraining, and does the gain come from *when* it retrains (timing) or from *which labelled data it keeps* (memory)?

## Units and datasets

- Unit of analysis for confirmatory tests: the **dataset** (median over its streams). Power simulation (`power_sim_36.py`, `power_sim_36b.py`): with 5 datasets a dataset-level one-sided Wilcoxon cannot reach p < 0.05/3 at all (smallest p = 1/32); a stream-level test ignores the shared dataset effect, which in Paper 1 gave 10-34% false positives. At effect dz = 1.0 and intra-dataset correlation 0.3, the dataset-level test reaches 0.84-0.87 power with 8 datasets and 0.93-0.96 with 10 (6-8 streams each). Target: **at least 8 independent traffic sources, 6-8 streams each.**
- Candidate datasets (independent captures; NetFlow re-extractions of the same traffic do not count as separate): UNSW-NB15, CICIDS2017 (corrected), CSE-CIC-IDS2018 (corrected; same extractor as CICIDS2017, so reported also with the two CIC sets merged as one unit), TON_IoT (network), BoT-IoT, CIC-IoT-2023, Edge-IIoTset, CIC-DDoS2019 (few families; sensitivity only). Each needs a Colab download check.
- Notebook 36 (`notebooks/36_dataset_check.ipynb`) applies a fixed eligibility rule to 13 candidates from 9 labs (adds HIKARI-2021, CIDDS-001, CTU-13, LITNET-2020, 5G-NIDD) and downloads the data itself where the source allows.
- Sensitivity analysis: the **lab** as unit (UNSW Canberra and CIC each count once), alongside the dataset as unit.
- Streams within a dataset differ by novel-family arrival order and sampled rows; quiet and drift rows are disjoint across streams where the dataset allows.

## Stream construction (fixes for the reviewers' and the audit's points)

- Warm-up: benign + seen families. Quiet stretch: held-out benign **plus seen-family attacks at the drift prevalence**, so no policy ever trains on an attack-free window.
- Drift stretch: **fixed evaluation traffic for every warm-up breadth** (same rows, same order), so breadth changes only the detector.
- Attack prevalence in drift windows: 2%, 5%, 10% (primary 5%), not 50-85%.
- Drift shape: abrupt, gradual (linear mixing over 10 windows), recurring (families leave and return).
- Time order kept where the dataset has it (CICIDS2017 days, CSE-CIC-IDS2018 days, UNSW-NB15 Stime); otherwise random order is stated as such.

## Policies (all start from the warm-up detector and are scored on every window)

| Policy | Timing | Memory | Labels |
| --- | --- | --- | --- |
| Frozen | never | - | 0 |
| Full sliding | every window | warm-up + last window | all of the last window |
| Full cumulative | every window | warm-up + all windows | all |
| Triggered-B | KS trigger (v3, calibrated on held-out streams) | accumulate or replace | B per fire |
| Periodic-B | every k windows, k set to match triggered spend | accumulate or replace | same total as triggered |
| Random-B | random windows, same count | accumulate or replace | same total |
| Uncertainty-B | every window, B least-confident rows | accumulate | same total |
| Onset-oracle-B | first drift window (true onset) | accumulate | same total |

"Accumulate" keeps the warm-up data plus all budgeted labels; "replace" keeps the warm-up data plus only the newest labels. B in {250, 1000, 2500}.

## Metrics

Per stream, over drift windows (and quiet windows reported separately): recall, FPR, precision, F1, **balanced accuracy (primary)**, an analyst-cost error (FN cost 10, FP cost 1, sensitivity at 1:1 and 100:1), labels spent, retrain count, detection latency, quiet false fires.

## Primary hypotheses (three, Holm-corrected, dataset = unit)

- **H1 Non-inferiority.** Triggered-2500 (accumulate) balanced accuracy is no worse than full cumulative retraining by more than a margin delta (one-sided test of median difference > -delta). Delta = 0.01 balanced accuracy (chosen by Sandesh, 2026-12-26).
- **H2 Timing.** At equal labels, triggered (accumulate) beats periodic and random (accumulate) on balanced accuracy.
- **H3 Memory.** At equal timing and labels, accumulate beats replace.

Exploratory: breadth effect on FPR and recall with fixed evaluation traffic; prevalence and drift-shape interactions; uncertainty sampling; detector models (notebook 39: random forest, XGBoost, MLP); CICIDS-only and merged-CIC sensitivity.

Each test reports its smallest attainable p; repetitions within a dataset are not evidence of generalisation to new datasets.

## Notebook plan (Sandesh's consolidated order)

36 power simulation + design (this file, the simulations, a dataset availability check) · 37 equal-budget timing and memory · 38 further datasets and drift shapes · 39 detector models · 40 final statistics and claims ledger.
