# Notebook 48: independent drift detectors, their limits, and their retraining performance

**Revision 2, approved by Sandesh on 2026-12-28 at commit 4a35298. The design is frozen.** Two reporting notes from the approval review were
added with the approval (section 13). They change no detector, reference, threshold, test or outcome.

Revision history: the first draft is commit 896de97 and revision 1 is e3ac653. Sandesh kept the
2,000-row references, R0 and R1, all six configurations and both parts, and asked for the corrections below. **Nothing has been run on
real data.** The notebook was built and tested on synthetic data only. The commit that records the approval is the plan of record; later
changes are dated revisions.

## 0. What changed

**Revision 2.** No experiment was added and no setting of a detector changed.

| Point in the review of revision 1 | Correction |
|---|---|
| Ties in the threshold-free measure | 1 for real above control, 0.5 for a tie, 0 for real below. Scores within 1e-9 are tied. The share of ties is reported, and identical windows give exactly 0.5 (section 3). |
| Holm floor | Revision 1 said that no configuration could reach 0.05 with six or fewer nonzero datasets. That holds only for the first step. Section 8 now gives the attainable value at every step. |
| Forced reference replacement described as false alarms | Reworded. The simulation replaced the reference on purpose, without an alarm, and counted single windows. These are threshold exceedances and not operational false-alarm rates (below and section 12). In the experiment, exceedances, alarms and reference updates are counted separately. |
| Oracle threshold in the simulation | The script alternated two models over the calibration windows and used one shared threshold. It now computes one threshold per model from the full calibration set, as section 5 says. The results were computed again (below). |
| Oracle overlaps and readings | Overlap is defined per fitted model. Its benign rows are outside R0, R1 and calibration. "Could not reach" is said only of the fixed reference. |
| Undefined MMD bandwidth | The configuration is excluded for that stream and counted. It is no longer scored as 0, which would have looked like a silent detector. |
| Equality with the bound | Its own status, counted separately. So are windows whose control is already over the threshold. |
| Grouped C2ST folds | Every fold needs at least 100 rows of each class, so both classes occur in training and evaluation. An infeasible window is reported, and the main comparison keeps it. |
| Calibration windows | Only the six disjoint windows share no rows. Rows recur across the 200 random ones. |

**Synthetic results computed again** (`design/limits_48b.py`, same synthetic streams). No conclusion moves. The oracle still detects 8 of 8 events
of every synthetic family in both traffic settings. Its single control detection, among 48 pairs, moved from varying to stable traffic, in the
family hardest to see. The tie rule changed one of the 60 detector rows (a paired share from 0.688 to 0.694). The replacement results are identical.
The simulation is smaller than the experiment: 60 random calibration windows and 600 known calibration rows, against 200 and 900.

**Why 2,000 rows everywhere** (revision 1). With stable synthetic traffic and R1, the first quiet window was made the reference and the other nine windows of
8 streams were scored. A threshold calibrated with 8,000 reference rows was then exceeded in 45 of 72 windows for KS and 30 of 72 for MMD, only because the
reference had become smaller. With 2,000 rows it was 0 of 72 for both. When traffic varies, 2,000 rows do not solve it: 41 and 42 of 72.
The price is some sensitivity: for the hardest visible family, KS detected 2 instead of 4 and MMD 3 instead of 5 of 8 synthetic events.

**Revision 1** gave R0 and R1 the same size (sharing 1,900 rows) and the same calibration windows, removed the claim of equal false-alarm rates and all unadjusted
p-values, defined the oracle, and separated 10 of 10 from 9 of 10 windows in the bound counts.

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
| MMD | square root of the biased (V-statistic) MMD² | features mapped to ranks against the 10,000 warm-up benign rows; mean of 3 Gaussian kernels at 0.5, 1 and 2 times the median positive distance between two halves of 2,000 other warm-up benign rows |
| C2ST | held-out AUC, mean of 2 folds | HistGradientBoosting, 50 iterations, 15 leaves, at least 20 rows per leaf, no early stopping, fixed seed; 2,000 reference against 2,000 current rows, no class weights needed |

* **MMD special cases:** without a positive distance the bandwidth is undefined. That configuration is then excluded for the stream, in 48A and 48B, and counted. It is
  never treated as a detector that stayed silent. A feature that is constant in the
  warm-up maps to 0.5 when unchanged and to 0 or 1 otherwise. Mapping and bandwidths never change after the warm-up.
* **C2ST folds:** one thread per fit, so results do not depend on the machine's cores. A fixed random half of positions (1,000 reference and 1,000 current rows per fold), the same for real and control. Every
  row is scored by the model that did not train on it. Held-out balanced accuracy at 0.5 is reported beside the AUC.
* **Duplicates:** identical vectors can fall in both folds. The share of held-out rows with an identical training row is reported. A
  sensitivity analysis with the fixed reference keeps identical vectors in one fold and weights folds by size. This breaks the pairing of folds for
  replaced rows, which is why it is not the main version. Every fold needs at least 100 reference and 100 current rows (5%), so both classes are present in
  training and evaluation; otherwise the window is reported as infeasible for this analysis only. It has no threshold of its own and gives only the threshold-free measure.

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
  reused) and 200 random ones (drawn from the same pool and the same 900 known rows; no repeat within a window, but rows recur across windows, and this is reported). No
  known row is in both a reference and a calibration window. No evaluation or control row is used.
* Threshold = max(highest disjoint window, 0.999 quantile of the random ones), as T1.
* **This fixes the procedure, not the rate.** Interpolation, ties, repeated rows, persistence and resets can all make achieved rates
  differ. For every configuration, three things are counted separately, in quiet windows and in the matched controls: single-window
  exceedances (fixed reference and in operation), two-window alarms, and windows scored after a reference update. They stand beside the detection counts. If they differ, the comparison is labelled as one at unequal false-alarm rates.
* **No common target rate.** The calibration pool holds 12,000 benign rows, six independent windows. A rate near 1 alarm per 100
  windows, with persistence and resets, cannot be estimated from that. Rates are not matched on evaluation windows or controls.
* **Threshold-free measure**, with the fixed reference: each of an event's 10 window pairs gives 1 if the real score is above the control score, 0.5 if they are tied
  (within 1e-9) and 0 if it is below; the event's value is their mean. The share of ties is reported. It depends on no threshold. A value of 0.5 means no net
  direction in these comparisons. It does not mean equal distributions.

## 4. Mathematical limits at 5%

R is one fixed reference; W and its control C differ only in a share p = 0.05 of rows (A_new instead of A_known).

1. **KS and MMD:** |D(R,W) − D(R,C)| ≤ p · D(A_new, A_known), by the reverse triangle inequality. For MMD: the biased estimate, on the MMD
   scale, with the same fixed kernel, bandwidth and feature mapping on both sides. The unbiased estimate can break it (`design/limits_48_unbiased.py`). For KS it
   is applied per feature and averaged, as in notebook 47.
2. **Each window gets one status:** *control already over the threshold*; *below the gap* (bound < threshold − control score: the swap could not
   reach the threshold); *equal to the gap* (within 1e-9; an alarm needs a score above the threshold, so this cannot exceed it either, but it is kept apart); or *inconclusive* (a bound above the gap proves nothing). Events: windows below the gap, with 10 of 10 and 9 of 10 counted separately.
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
* **Negatives:** 4,000 warm-up benign rows outside R0 and R1, and 500 known-family rows that no stream, control or calibration window uses. After the controls,
  every known family has at least 14,000 unused rows.
* **No overlap, per fitted model:** none of a model's training rows is in a calibration window or in a window that this model scores. The new-family rows of the
  other half are its training rows on purpose.
* **Score:** share of rows with predicted probability ≥ 0.5. **Threshold:** the section 3 rule applied to each model's own scores of the full calibration set (206 windows), and never below
  0.005 (10 rows). A model's threshold is used only for the windows that this model scores, in the real stream and in the control.
* **Detected:** two windows in a row above their thresholds. Both, real only, control only and neither are recorded. The share of scored
  new-family rows identical to a training row is reported.

| Oracle | Configuration | Reading |
|---|---|---|
| Real only | Real only | A new-family arrival visible to both in this pair |
| Real only | Silent, all 10 windows below the gap (KS, MMD) | Recognisable with labels; with the fixed reference this score could not reach its threshold through the swap. In operation the reference may have moved |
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
* Seconds per window (one thread), calibration time and peak extra memory per detector.

## 7. 48B: retraining

* All six configurations with notebook 45's unchanged `runner.py`, random forest, cumulative memory, seeds and weighted error
  (10 FN + FP) / 60,000: triggered, and its own periodic schedule with the same number of purchases (chosen with hindsight, as in 45).
* Frozen, fixed periodic (windows 4, 10, 16, 22, 28) and T1 come from notebook 45. The frozen run is repeated in every stream. The others are repeated in one stream
  per dataset, the first where T1 bought labels (CSE-CIC-IDS2018 has none, so its first stream). All must match.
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
* **Attainable values, stated now.** With m nonzero dataset differences the smallest one-sided p of a test is 1/2^m. Holm multiplies it by 6 at the first step, 5 at
  the second, down to 1 at the last. Step-specific lower bounds before the running maximum (not final adjusted
  p-values, see section 13):

  | Nonzero datasets | p itself | step 1 (×6) | step 2 (×5) | step 3 (×4) | step 4 (×3) | step 5 (×2) | step 6 (×1) |
  |---|---|---|---|---|---|---|---|
  | 8 | 0.0039 | 0.023 | 0.020 | 0.016 | 0.012 | 0.008 | 0.004 |
  | 7 | 0.0078 | 0.047 | 0.039 | 0.031 | 0.023 | 0.016 | 0.008 |
  | 6 | 0.0156 | 0.094 | 0.078 | 0.063 | **0.047** | 0.031 | 0.016 |
  | 5 | 0.0313 | 0.188 | 0.156 | 0.125 | 0.094 | 0.063 | **0.031** |

  An adjusted p is never below that of an earlier step, so a later step passes only if all earlier ones do. If every test has at most six nonzero datasets, the first step
  cannot pass and so none can. A single configuration with six can still pass from step 4, and one with five at step 6, behind configurations with
  more nonzero datasets. Example: 1/256, 1/256, 1/256, 1/64, 0.5 and 1 give 3/64 = 0.047 at step 4. With four or fewer nonzero datasets 0.05 is out of reach.
  Each test is saved with its m, own floor, rank, multiplier and adjusted p. The first-step value is not used to call a single result impossible.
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
  columns; an undefined bandwidth; ties; forbidden row overlaps stop the run; restart from a checkpoint gives identical results; each check is made to fail once (`tests/test_main48.py`).
* **During the run:** T1 reproduced; KS and MMD bounds hold in every window; the C2ST family part is within its limit; no overlap between references,
  calibration, oracle training and evaluation rows. A failed stream stops the run and is reported, never dropped.
* One checkpoint per stream and part. Saved in `results/48/`: all streams, seeds, code and plan hashes, environment and times. An independent
  recheck follows.
* **Run time:** timed on synthetic data with 4 processor cores, for one complete stream with calibration, monitoring, two alarms
  and resets, and the oracle: 85 seconds with 19 features, 204 with 78 and 310 with 145. One retraining run with five purchases took 8, 15 and 23 seconds, and a
  stream needs at most 12 different runs. For 40 streams this gives about 2.5 hours for 48A and at most 2 hours for 48B on 4 cores. A standard Colab machine has 2 cores,
  so 5 to 9 hours in total is a rough estimate. Every finished stream is kept if Colab disconnects.

## 12. Limits stated in advance

One setting per detector, one window size, one attack share, sudden arrivals, testbed data replayed under control, eight datasets already examined in earlier
notebooks. A 2,000-row reference is less sensitive than T1's 10,000. After an alarm the reference is one window, which represents benign traffic
poorly when it varies: in the simulation with varying traffic, single-window threshold exceedances in quiet windows rose from 17-21% to 53-63%
across the KS and MMD versions after a forced replacement. These are repeated windows of 8 streams and are not operational false-alarm rates.
T1 has the same reset rule and also moves from 10,000 to 2,000 rows; this is disclosed, and T1 is not changed.

## 13. Reporting notes added with the approval (2026-12-28)

1. **Holm (section 8).** Every column of the table in section 8 is a *step-specific lower bound before the running maximum*. It is not a final adjusted p-value and may be
   unattainable once the earlier steps are counted. Example: six raw values of 1/256 give 6/256 at every step, although the bound of the last step is 1/256. Only the final
   adjusted p-value (`p_holm`) is interpreted. The bounds are printed in a separate table.
2. **Threshold-free measure (sections 3 and 6).** It is exported by dataset: for each configuration all eight dataset values, their equal-weight mean, their median, the median
   without each lab, the share of ties and the number of events behind each value. Undefined events are left out and counted.
3. **Missing values.** A summary with nothing to summarise is reported as missing, never as 0. A test without a defined dataset is "not available" and
   still counts among the six in Holm. In the first test runs, empty-mean warnings came from leaving out the only lab of a configuration that had been made undefined on purpose.

## References

* Gretton, Borgwardt, Rasch, Schölkopf and Smola, "A Kernel Two-Sample Test", JMLR 13, 2012.
* Lopez-Paz and Oquab, "Revisiting Classifier Two-Sample Tests", ICLR 2017 (arXiv 1610.06545). They use accuracy; AUC needs no cutoff.
* Rabanser, Günnemann and Lipton, "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", NeurIPS 2019.
* Schrab et al., "MMD Aggregated Two-Sample Test", JMLR 24, 2023 (several bandwidths instead of choosing one).
