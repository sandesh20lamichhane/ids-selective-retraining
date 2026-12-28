# Notebook 48: independent drift detectors, their limits, and their retraining performance

**Revision 1, 2026-12-28, for Sandesh's approval.** The first draft is commit 896de97. Sandesh chose to revise it and keep both
references. **Nothing has been built for or run on real data.** Only synthetic data was used (`design/limits_48.py`,
`design/limits_48b.py`). The commit that records the approval becomes the plan of record; later changes are dated revisions.

## 0. What changed in revision 1

| Issue in the review | Change |
|---|---|
| R1 leaves 474 known-attack rows for 600 calibration places | Correct. References now have 2,000 rows, so R1 needs only 100 known rows. The other 900 serve calibration, and the six disjoint windows (600 rows) reuse none. |
| R0 and R1 differ in reference and calibration | R0 and R1 now have the same size, share 1,900 rows, differ only in the last 100, and use identical calibration windows. T1 stays separate, as published. |
| C2ST goes from 4,000 to 2,000 reference rows after an alarm | Always 2,000 reference rows, before and after an update. The same now holds for KS and MMD (reason in section 2). |
| The same calibration procedure does not give the same false-alarm rate | The claim is removed. Achieved rates are reported per detector, on quiet windows and matched controls. A common target rate cannot be calibrated here (section 3). |
| Unadjusted p-values in the decision rule | Removed. One Holm family of six per part, fixed now. Detectors and references are compared directly, by paired effects. |
| Oracle undefined | Cutoff, training rows, calibration and reading fixed in section 5. |
| Bound and event wording | 10 of 10 and 9 of 10 windows counted separately; "inconclusive" when the bound does not settle it; special cases named; the general expression is replaced by the review's version for 100 replaced rows. |

**One departure from the review.** It suggested 10,000 or 8,000 rows for KS and MMD and 2,000 for C2ST. All three use 2,000.
On synthetic data with stable traffic, a threshold calibrated with 8,000 reference rows was exceeded in 63% (KS) and 42% (MMD)
of quiet windows once an alarm had replaced the R1 reference by one 2,000-row window, only because the reference had become smaller.
With 2,000 rows throughout it was 0%. The price is some sensitivity: for the hardest visible family, KS detected 2 instead of 4
and MMD 3 instead of 5 of 8 synthetic events.

## 1. Status and what is the same for every detector

**Exploratory.** Designed after notebooks 45-47 were read. Notebook 45 is not changed, 47 is not retuned, and T1, T2 and T0 keep
their roles. One notebook, two parts with separate checkpoints: **48A** (do other alarms distinguish a new family?) and **48B**
(do they improve retraining?). **All six configurations go through 48B, whatever 48A shows.**

* The 8 primary datasets, 5 labs, 40 streams, 5% attacks, 30 windows of 2,000 rows, 80 events (A at window 10, B at 20), and
  the matched controls of notebook 45. Stream hashes, benign rows and replacement identities are verified first.
* Warm-up medians for missing values; an alarm after two windows in a row above the threshold; after an alarm the reference
  becomes the whole firing window. Rows, order, folds and seeds are the same in a real window and its control.
* Purchases as in notebook 45: 500 labels per alarm, at most 2,500, none after window 28.
* **T1 is reproduced first** (thresholds, scores, alarms, purchases, and the paired counts 15 both, 1 real only, 0 control only,
  64 neither) and shown unchanged beside the new results.

## 2. References and detectors

* **Common part:** 1,900 of the 10,000 warm-up benign rows, one fixed random choice per stream.
* **R0** = common part + 100 other warm-up benign rows. **R1** = common part + 100 of the 1,000 warm-up known-family rows.
  So R1 minus R0 measures reference composition only.
* After the first alarm both arms use the firing window, so R0 and R1 then differ only through *when* they fired. Fixed-reference
  scores are therefore saved for every window as well.
* KS with R0 is close to T1 but is not T1: its reference is smaller and its calibration rows differ. The difference is reported.

| Detector | Score | Fixed settings |
|---|---|---|
| KS | mean per-feature KS | as T1 |
| MMD | square root of the biased (V-statistic) MMD² | features mapped to ranks against the 10,000 warm-up benign rows; mean of 3 Gaussian kernels at 0.5, 1 and 2 times the median positive distance among 2,000 warm-up benign rows |
| C2ST | held-out AUC, mean of 2 folds | HistGradientBoosting, 50 iterations, 15 leaves, at least 20 rows per leaf, no early stopping, fixed seed; 2,000 reference against 2,000 current rows, no class weights needed |

* **MMD special cases:** no positive distance gives a score of 0 for the stream, reported as undefined. A feature that is constant in the
  warm-up maps to 0.5 when unchanged and to 0 or 1 otherwise. Mapping and bandwidths never change after the warm-up.
* **C2ST folds:** a fixed random half of positions (1,000 reference and 1,000 current rows per fold), the same for real and control. Every
  row is scored by the model that did not train on it. Held-out balanced accuracy at 0.5 is reported beside the AUC.
* **Duplicates:** identical vectors can fall in both folds. The share of held-out rows with an identical training row is reported. A
  sensitivity analysis with the fixed reference keeps identical vectors in one fold and weights folds by size. This breaks the pairing of folds for
  replaced rows, which is why it is not the main version. A fold with under 5% of the current rows is reported as infeasible.

**Why R1 is worth testing.** With R0, known attacks already count as drift, so swapping them for a new family changes little. On synthetic
data (8 streams, easily separable new family; detected in real / in control):

| | KS | MMD | C2ST | Oracle |
|---|---|---|---|---|
| R0, stable benign traffic | 0/0 | 0/0 | 0/0 | 8/0 |
| R1, stable benign traffic | 8/0 | 8/0 | 8/0 | 8/0 |
| R0, benign traffic varies | 1/1 | 1/1 | 1/1 | 8/0 |
| R1, benign traffic varies | 1/1 | 1/1 | 6/1 | 8/0 |

The simulation has 40 features and 60 random calibration windows. It guided the design and is not evidence about real traffic.

## 3. Calibration and achieved false alarms

* **The same calibration windows for all six configurations:** 6 disjoint windows (1,900 benign pool rows + 100 known rows each, no row
  reused) and 200 random ones (drawn from the pool and the 900 known rows, no repeat within a window; repeats across windows reported). No
  known row is in both a reference and a calibration window. No evaluation or control row is used.
* Threshold = max(highest disjoint window, 0.999 quantile of the random ones), as T1.
* **This fixes the procedure, not the rate.** Interpolation, ties, repeated rows, persistence and resets can all make achieved rates
  differ. For every configuration: number of calibration windows, quiet alarms and exceedances per 100 windows, and alarms in the matched controls,
  always beside the detection counts. If they differ, the comparison is labelled as one at unequal false-alarm rates.
* **No common target rate.** The calibration pool holds 12,000 benign rows, six independent windows. A rate near 1 alarm per 100
  windows, with persistence and resets, cannot be estimated from that. Rates are not matched on evaluation windows or controls.
* **A threshold-free measure is added:** the share of an event's 10 window pairs in which the real score is above the control score (fixed
  reference; 0.5 = no difference). It does not depend on any threshold or false-alarm rate.

## 4. Mathematical limits at 5%

R is one fixed reference; W and its control C differ only in a share p = 0.05 of rows (A_new instead of A_known).

1. **KS and MMD:** |D(R,W) − D(R,C)| ≤ p · D(A_new, A_known), by the reverse triangle inequality. For MMD: the biased estimate, on the MMD
   scale, with one fixed kernel, bandwidth and feature mapping. The unbiased estimate can break it (`design/limits_48_unbiased.py`). For KS it
   is applied per feature and averaged, as in notebook 47.
2. **Each window gets one status:** *control already over the threshold*; *below the gap* (bound < threshold − control score: the swap could not
   reach the threshold); or *inconclusive* (a bound above the gap proves nothing). Events: windows below the gap, with 10 of 10 and 9 of 10 counted separately.
3. **Necessary share** = gap / D(A_new, A_known), with everything else frozen. Below it the threshold cannot be reached; above it nothing is
   guaranteed. Undefined if the distance is 0.
4. **C2ST:** for a *fixed* classifier and fixed reference scores, the swap changes held-out AUC by at most the replaced fraction (5% over the
   two equal folds) and balanced accuracy by at most half of it. **The detector refits on every window, so this is not a bound on its score.**
   The real − control change is split into a *family part* (real-window classifier applied to both held-out sets) and a *refit part*, with no
   bound claimed for the second.
5. **Any detector, illustration only:** with a common background and 100 independent replacement draws, coupling limits the extra
   chance of an alarm to 1 − (1 − TV)^100, TV being the total variation distance between the families. It is small only for nearly identical
   families, so a 5% share does not by itself hide a family. Finite pools and repeated rows break the independence, so no number is computed from it.

Bounds use the fixed initial reference. Operational alarms are reported separately, because the references of a pair can diverge after an alarm.

## 5. Oracle (yardstick only)

It uses labels of the new family, including from later windows. It is not a detector and never selects a policy, setting or event.

* **Model:** HistGradientBoosting with the C2ST settings, no class weights. One model scores the event's even windows and is trained on the
  new-family rows of its odd windows, and the reverse (500 rows each).
* **Negatives:** 4,000 warm-up benign rows and 500 known-family rows that no stream, control or calibration window uses. After the controls,
  every known family has at least 14,000 unused rows. So no training row is in a calibration or scored window.
* **Score:** share of rows with predicted probability ≥ 0.5. **Threshold:** the section 3 rule on the same calibration windows, separately for
  each of the two models, and never below 0.005 (10 rows).
* **Detected:** two windows in a row above their thresholds. Both, real only, control only and neither are recorded. The share of scored
  new-family rows identical to a training row is reported.

| Oracle | Configuration | Reading |
|---|---|---|
| Real only | Real only | A new-family arrival visible to both in this pair |
| Real only | Silent, windows below the gap (KS, MMD) | Recognisable with labels; this score could not reach its threshold through the swap |
| Real only | Silent, otherwise | Recognisable with labels; not detected |
| Any | Both | Alarm also without a new family |
| Not real only | Any | Not shown to be recognisable with these features. This does not prove that no detector could see it. The observed pair is still reported. |

A real-only alarm describes a pair and does not prove what caused it. The oracle has labels that no drift detector has, so a gap to it
is not by itself a fault of the detector. Differences between KS and MMD or C2ST are differences between methods; they do not isolate the effect of averaging.

## 6. 48A: outcomes

* **Lead measure, per dataset:** (real only − control only) / paired events. All eight values, median, equal-weight mean, and leave-one-lab-out.
* The threshold-free measure of section 3, summarised the same way.
* **Direct paired contrasts of the lead measure:** R1 − R0 for each detector; MMD − KS and C2ST − KS for each reference. Effects and
  eight values only, no test. Two different test verdicts are never used as evidence that two methods differ.
* First-alarm delay (misses shown, and counted as 10 windows in one version), share of degraded events detected, first alarms while frozen
  recall is below 0.8, quiet alarms, and score against frozen error (Spearman and AUROC as in PREREG_45 5a, undefined cases counted).
* Seconds per window, calibration seconds and peak extra memory per detector.

## 7. 48B: retraining

* All six configurations with notebook 45's unchanged `runner.py`, random forest, cumulative memory, seeds and weighted error
  (10 FN + FP) / 60,000: triggered, and its own periodic schedule with the same number of purchases (chosen with hindsight, as in 45).
* Frozen, fixed periodic (windows 4, 10, 16, 22, 28) and T1 come from notebook 45. One stream per dataset is repeated to confirm the match, one
  where T1 bought labels wherever there is one (CSE-CIC-IDS2018 has none).
* **Lead measure:** periodic minus triggered error at equal purchases, stream means within each dataset, ties from zero purchases included. All eight
  values, median relative change, whether the 10% practical benchmark is met, leave-one-lab-out, harm check as in PREREG_45.
* **Also shown, with labels beside every number:** against frozen, fixed periodic and T1. A gain over T1 without a gain over the matched
  schedule leaves the timing benefit unresolved, and does not show that spending caused the gain.
* Purchase windows, labels used and left, FN, FP, recovery delay, run time.

## 8. Statistics

* Dataset is the unit (n = 8, five labs; three labs have two datasets each). Exact one-sided signed-rank tests of the lead measures (above 0), rules as
  in PREREG_45 3a, two-sided p also shown.
* **Two families, one per part, each with the six configurations; Holm within each.** Only adjusted p-values are used for wording: below 0.05
  is "evidence in this exploratory study"; anything else is "no evidence shown", never "equal" or "no effect".
* **Attainable values, stated now:** the smallest adjusted p at the first Holm step is 0.023 with 8 nonzero datasets, 0.047 with 7, and 0.094 with 6. With six or fewer
  nonzero datasets no configuration can reach 0.05. Effects and the eight values therefore carry the report.
* The 80 event pairs are counts, not independent observations.

## 9. Possible outcomes and their readings (fixed now)

| Outcome | Reading |
|---|---|
| Alarms in real and control alike, similar error | Little evidence that these alarms target new families, for the tested methods and settings |
| R1 separates better than R0 | Reference composition matters in this design |
| Better separation, similar error | Distinguishing a new family did not become better retraining timing under this policy |
| Lower error only with more labels | A label and performance trade-off; timing unresolved |
| Lower error than the matched schedule | Effects, differences between datasets and lab sensitivity reported; fresh data needed for a confirmatory claim |
| No consistent advantage | Limited to these methods, streams and budgets; not evidence of equivalence or universal failure |

## 10. What belongs elsewhere

* **Second IDS classifier: notebook 49**, as agreed. Drift scores do not use the IDS, so only 48B would change.
* **Unseen datasets: not in 48.** Recommendation: if one or two are added, use them once, after 70 and before 71, with every setting frozen and
  separate from the original eight. They must pass the notebook 42 conflict rule. This is not on the agreed roadmap and is Sandesh's decision.
* Budget, schedules, gradual and recurring drift, memory: notebook 70, as agreed.

## 11. Checks, outputs and run time

* **Tests on synthetic data before hand-over:** identical real and control inputs give identical results; a known injected shift is detected; constant
  columns; forbidden row overlaps stop the run; restart from a checkpoint gives identical results; each check is made to fail once.
* **During the run:** T1 reproduced; KS and MMD bounds hold in every window; the C2ST family part is within its limit; no overlap between references,
  calibration, oracle training and evaluation rows. A failed stream stops the run and is reported, never dropped.
* One checkpoint per stream and part. Saved in `results/48/`: all streams, seeds, code and plan hashes, environment and times. An independent
  recheck follows.
* **Run time:** the earlier 3-4 hours was a guess. A complete calibration, monitoring and reset cycle will be timed on synthetic data with the real feature
  counts, and the estimate given with the notebook.

## 12. Limits stated in advance

One setting per detector, one window size, one attack share, sudden arrivals, testbed data replayed under control, eight datasets already examined in earlier
notebooks. A 2,000-row reference is less sensitive than T1's 10,000. After an alarm the reference is one window, which represents benign traffic
poorly when it varies: in the simulation, threshold exceedances in quiet windows then rose from about 18% to 53-58% for every KS and MMD version.
T1 has the same reset rule and also moves from 10,000 to 2,000 rows; this is disclosed, and T1 is not changed.

## References

* Gretton, Borgwardt, Rasch, Schölkopf and Smola, "A Kernel Two-Sample Test", JMLR 13, 2012.
* Lopez-Paz and Oquab, "Revisiting Classifier Two-Sample Tests", ICLR 2017 (arXiv 1610.06545). They use accuracy; AUC needs no cutoff.
* Rabanser, Günnemann and Lipton, "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", NeurIPS 2019.
* Schrab et al., "MMD Aggregated Two-Sample Test", JMLR 24, 2023 (several bandwidths instead of choosing one).
