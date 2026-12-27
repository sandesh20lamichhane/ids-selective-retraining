# Pre-registration, notebook 44 (Paper 2 main experiment)

**Status: DRAFT, not frozen.** Sandesh reviews this text together with the notebook 43 pilot. It is frozen only
after that review. Once frozen, the commit hash goes into notebook 44 before any model that compares policies is
fitted. After freezing, any change is recorded as a dated addendum with its own commit and is never edited in
place. The full rationale is in `design/DESIGN_42.md`. If the two texts disagree, this file governs.

## 1. Data (fixed by notebook 42 run 2, commit 43952a0)

* Primary: 8 datasets from 5 labs, with 5 streams each from the saved indices `results/42/streams/*.parquet`.
  * UNSW Canberra: UNSW-NB15, TON_IoT.
  * CIC: CICIDS2017, CSE-CIC-IDS2018.
  * CTU Prague: CTU-13.
  * Oulu: 5G-NIDD.
  * Ben-Gurion University: Kitsune, N-BaIoT.
* Notebook 44 checks each stream file against the sha256 prefixes saved in `results/42/42_meta.json` before it runs.
* Not run in notebook 44: CIC-IoT-2023 flood (robustness, notebook 45). Edge-IIoTset, HIKARI-2021, LITNET-2020
  and CIDDS-001 are reported in the data audit only.

## 2. Policies (code `src/paper2/runner.py` at the commit pinned in notebook 44)

* Common settings:
  * Warm-up model: a random forest (100 trees, max_depth 12, seeded), fitted on 10,000 benign rows plus 1,000
    seen-family rows. Missing values (from ±inf) are filled with the warm-up median.
  * Each retrain buys 500 labels, drawn uniformly from the window just seen. The budget is 2,500 per stream.
  * Memory: the warm-up data plus all purchased labels, unless stated otherwise.
  * Labels arrive with no delay.
* **Triggered:** the v3 KS trigger. The threshold is max(max of disjoint nulls, the 0.999 permutation quantile),
  computed on the shared benign calibration pool. The trigger needs 2 consecutive exceedances, and after a fire
  its reference moves to the window that fired.
* **Periodic, budget-matched (primary comparator):** the same number of purchases as triggered, at windows
  round((j+1)·30/(n+1)) − 1. This comparator is retrospective.
* **Periodic, fixed schedule (S2):** buys at windows 5, 11, 17, 23 and 29 until the budget is used.
* **Random-time (S3):** the same number of purchases as triggered, at windows drawn uniformly, seed + 1.
* **Triggered, replace memory (S4):** keeps the warm-up data plus only the newest purchase.
* **Full-label cumulative (S1):** retrains after every window on all labels seen so far.
* **Frozen:** reference only.

## 3. Primary hypothesis and test

H1: triggered retraining has lower cost-weighted error, (10·FN + FP)/flows over the 30 monitored windows, than
budget-matched periodic retraining.

* **Statistic:** d_i = mean over 5 streams of (C_periodic − C_triggered) for dataset i, i = 1…8.
* **Test:** exact one-sided Wilcoxon signed-rank (`alternative='greater'`, zeros dropped), α = 0.05.
  * The smallest attainable p is 1/256.
  * There is no multiplicity correction, because this is the only primary test.
  * The exact two-sided p is reported alongside.
* **Support for H1:** p < 0.05. The leave-one-dataset-out and leave-one-lab-out medians of d_i are reported as
  consistency checks. They are not tested, and they do not change the verdict.
* **Effect:** the median d_i, plus the Hodges-Lehmann shift with its exact 95% CI.
* **Practical significance (reported separately):** r_i = d_i / C_periodic,i.
  * If C_periodic,i = 0: r_i = 0 when C_triggered,i = 0, and otherwise r_i = −1.
  * The threshold is met if the median r_i ≥ 0.10.
  * The four possible combinations are each reported in words. For example: "statistically significant, below
    the practical threshold".
* **Harm:** reported if the two-sided p < 0.05, the median d_i < 0, and the Hodges-Lehmann 95% CI lies entirely
  below 0.
* **No evidence:** a non-significant result is reported as "no evidence of benefit", never as equivalence.

## 4. Secondary tests (Holm across S1-S4, α = 0.05; each with exact p, median, Hodges-Lehmann CI)

* **S1, non-inferiority:** one-sided Wilcoxon on the dataset means of (BA_triggered − BA_full + 0.01), where BA
  is balanced accuracy over the 30 windows. Margin 0.01; the justification is in DESIGN_42 §3.
* **S2:** C_fixed − C_triggered. One-sided, triggered better. Labels used and unused budget are reported next to
  it.
* **S3:** C_random − C_triggered. One-sided, triggered better.
* **S4:** C_replace − C_accumulate. Two-sided, because no direction is predicted.

## 5. Sensitivity and exploratory analyses (labelled as such; no claims from them alone)

* **Unseen vectors:** H1 recomputed on rows whose exact feature vector (the notebook 42 row hash) does not occur
  in the stream's warm-up. Run in notebook 44.
* **Lab level:** Wilcoxon on 5 lab means (at least p = 1/32, so a direction check only), plus leave-one-lab-out.
* **Without the onset windows (10, 20); drift windows only:** notebook 44.
* **Notebook 45:**
  * label delay of 1 and 3 windows;
  * prevalence of 2% and 10%;
  * UNSW with TTL restored;
  * 250 and 1,000 labels per retrain;
  * cost ratios 1:1 and 100:1;
  * the CIC-IoT-2023 flood subset.
* **Reported for every policy:** labels, unused budget, retrains, fit seconds, recovery delay, false alarms per
  10,000 benign, misses per 1,000 attacks, and quiet-period false fires.

## 6. Error control and power (design/power_sim_42.py, 100,000 null runs)

* **False-positive rates with the 5-lab structure:**
  * one-sided: 0.046-0.053;
  * two-sided, either direction: 0.047-0.057, depending on the between-dataset share of variance.
* **Power:** 80% one-sided power needs a dataset-level effect of about 1.1-1.2 SD.
* **The pilot (notebook 43) is a feasibility check.** It sets no policy, parameter or sample size.

## 7. Deviations

None yet. Any deviation will be dated and committed here before notebook 44 is run. If one is found afterwards,
it will be dated and committed with an explanation, and the paper will report it.
