# Notebook 48: independent drift detectors, their limits, and their retraining performance (plan for review)

Written 2026-12-28. **DRAFT for Sandesh's review. No code for the real data exists and nothing has been run on it.**
Only synthetic data was used to prepare this plan (`design/limits_48.py`). When approved, the commit that says so is the
plan of record; later changes are dated revisions.

**Exploratory.** Designed after the results of notebooks 45-47 were seen, so every p-value here is descriptive. Notebook 45
stays as it is, notebook 47 is not retuned, and T1 (primary), T2 and T0 keep their roles. One notebook, two parts:

* **48A** detector diagnostics: does MMD or a classifier two-sample test (C2ST) see new families that T1's mean KS misses?
* **48B** retraining: does any new trigger reduce weighted error? **Every trigger in section 2 goes through 48B, whatever
  48A shows.** Detector settings are fixed here and never chosen from drift, detection or cost results.

## 1. What is the same for every detector

* The 8 primary datasets, 40 streams, 5% attacks, 80 events (family A at window 10, B at 20) and the matched controls of
  notebook 45 (same benign rows, new-family rows replaced by unused known-family rows). Same seeds.
* Same preprocessing (warm-up medians), windows of 2,000 rows, two-window persistence, and reference update: after a
  fire the reference becomes the window that fired.
* **Same false-alarm calibration, without evaluation data.** The same calibration windows for every detector (6 disjoint
  and 200 random windows from the calibration pool and warm-up known-family rows, T1's seed), and the same rule: threshold
  = max(highest disjoint window, 0.999 quantile of the random ones). The rule uses only the order of the scores, so if
  monitored windows were exchangeable with calibration windows, every detector would have about the same false-alarm rate per
  window. Real traffic is not exactly exchangeable, so the realised rate on the 400 quiet windows and in the controls is
  reported beside every detection count. Thresholds are not adjusted afterwards.
* Purchases as in notebook 45: 500 labels per fire, at most 2,500, none after window 28.

## 2. Detectors, fixed settings

| Detector | Score | Settings |
|---|---|---|
| KS (T1) | mean per-feature KS | unchanged, `triggers.py` |
| MMD (Gretton et al., 2012) | square root of the biased (V-statistic) MMD² | features mapped to ranks against the warm-up benign rows; mean of 3 Gaussian kernels with bandwidth 0.5, 1 and 2 times the median distance between 2,000 warm-up benign rows |
| C2ST (Lopez-Paz and Oquab, 2017) | held-out AUC, mean of 2 folds | HistGradientBoosting, 50 iterations, 15 leaves, at least 20 rows per leaf, no early stopping, fixed seed; 4,000 fixed reference rows against the 2,000 window rows, classes weighted equally; every row scored by the model that did not train on it |

* The rank mapping, bandwidths and fold positions are fixed per stream from warm-up data and seeds, never from monitored
  windows. After a fire only the reference sample changes. Real and control windows use the same row order and folds.
* Lopez-Paz and Oquab use accuracy; AUC is used here because it needs no cut-off. On synthetic data AUC and the KS
  distance between held-out scores performed alike, so the more common one was taken.

### Which reference: the main point for review

T1's reference holds benign rows only. Known attacks are then already "drift", so replacing them with a new family changes
the score little, even if the new family is easy to recognise. On synthetic data (6 streams per case, 5% attacks):

| Detected in real / in control, easily separable new family | Benign reference (T1's) | Reference with known attacks at 5% |
|---|---|---|
| Stable benign traffic: KS, MMD, C2ST | 0/0, 0/0, 0/0 | 6/0, 6/0, 6/0 |
| Benign traffic varies between windows: KS, MMD, C2ST | 0/0, 0/0, 0/0 | 0/0, 0/0, 4/0 |

(The simulation is simplified: 40 features, 60 random calibration windows, 4,000 reference rows for MMD, ranks taken against each
reference. It guides the design and is not evidence about real traffic.)

So a failure with T1's reference alone could be the reference's fault, not the detector's. Both are therefore run:

* **R0, benign reference (as T1).** 10,000 warm-up benign rows. The strict comparison: only the detector changes.
* **R1, benign + known attacks at 5%.** The same benign rows plus 526 of the 1,000 warm-up known-family rows (fixed random
  choice). The other 474 are used for the calibration windows, so no row is in both.

This gives six triggers: KS, MMD and C2ST, each with R0 and R1. KS with R0 is T1. KS with R1 is a diagnostic, not a new T1.
R0 is listed first in every table; no reference is picked afterwards.

## 3. Mathematical limits at a 5% share

Notation: R reference, W real window, C its control. W and C share their benign rows and differ in a share p = 0.05 of
rows (A_new instead of A_known). The reference is fixed; after an operational update the statement holds for the new
reference only when real and control use the same one.

1. **KS and MMD.** Both are distances induced by a norm on distributions, and W − C = p (A_new − A_known) exactly. The
   reverse triangle inequality gives |D(R,W) − D(R,C)| ≤ p · D(A_new, A_known).
   * For MMD this is Sandesh's bound. It is exact for the biased estimate with one fixed kernel, bandwidth and feature
     mapping, on the MMD scale (not MMD²). The unbiased estimate is not a norm and can break it: it did in 1,123 of 3,000
     small random examples (`design/limits_48_unbiased.py`), the biased one in none. A kernel with values in [0, 1] gives at most p√2 = 0.071.
   * For mean KS the same argument applies feature by feature; it is the notebook 47 bound.
2. **C2ST.** For one *fixed* scoring function the held-out AUC is linear in the window's rows, so swapping the family
   changes it by at most p. **The detector refits its classifier on every window, so this is not a bound on its score.** The
   real-control difference is therefore reported in two parts: *family part* (the classifier fitted on the real window,
   applied to real and to control held-out rows; at most 0.05 in size) and *refit part* (the rest; no bound claimed). No
   "out of reach" verdict is given for C2ST.
3. **Any detector.** 5% of 2,000 rows is 100 rows. For any test, the extra chance of an alarm in W over C is at most
   1 − (1 − p·TV)^2000 when rows are drawn independently (TV = total variation distance between the two families). That is small only when the
   families are almost identical. **So the 5% share alone does not hide a family.** What can hide it is averaging,
   the reference, or a threshold set by benign variation.

### Telling "nobody could see it" from "this detector misses it"

A labelled **oracle** is added as a yardstick. It is not a detector anyone could deploy. The same HistGradientBoosting is trained to
separate the event's new family from warm-up benign and known-family rows (trained on the event's even windows and applied to
the odd ones, and the reverse). Its score is the share of rows flagged, with the same calibration windows, threshold rule
and persistence. On synthetic data it detected every new family at 5%, including ones KS, MMD and C2ST missed.

| Order | Finding for an event | Reading |
|---|---|---|
| 1 | Oracle does not separate real from control | Not shown to be visible at 5% with these features. Not proof that no detector could see it. |
| 2 | Oracle does; the detector is out of reach (KS, MMD: p·D(A_new, A_known) below threshold − control score in at least 9 of 10 windows) | Visible, but this score cannot show it at this share, with this reference and threshold |
| 3 | Oracle does; the detector is within reach (or is C2ST) and silent | Visible, but missed |
| 4 | The detector fires in real and not in control | Family-specific detection |
| 5 | The detector fires in both | Alarm not specific to the new family |

"KS averaging misses it" is said only for events where the oracle separates, KS with the same reference does not, and
MMD or C2ST fires in real only. Bounds use the fixed initial reference; detections use the operational, updated one, and tables label which.

## 4. 48A: what is reported

* Per detector and reference: events detected in real, in control, real only, control only, missed; detection delay; quiet
  alarms per 100 windows; first alarms while frozen recall is below 0.8 (potentially useful only).
* Gap, largest possible family contribution and change that occurred, per event (KS, MMD); family and refit parts (C2ST); the
  reading table above. Approximate share at which the family could reach the threshold (KS, MMD), holding the control score fixed.
* Relevance: Spearman correlation of the fixed-reference score with the frozen model's weighted error, and AUROC for degraded
  windows, defined as in PREREG_45 section 5a.
* **Dataset level (n = 8):** real minus control detection rate, exact two-sided signed-rank test, with zeros, smallest
  attainable p, per-dataset values and lab-level means. Holm over MMD and C2ST within each reference.
* Fixed wording: "separates new families" if the median rate difference is above 0 and the unadjusted two-sided p < 0.05; "some separation" if the
  pooled real-only count exceeds control-only without that; otherwise "no separation". Never "significant" as a claim.
* Cost: seconds per window, calibration seconds and peak extra memory, per detector, on the same machine.

## 5. 48B: retraining

* The five new triggers run through notebook 45's unchanged `runner.py` and random forest, same seeds, same accumulate
  memory, weighted error (10 FN + FP) / 60,000. Runs: triggered and its own budget-matched periodic.
  Frozen, fixed periodic and T1-triggered results come from notebook 45; one stream per dataset is repeated to
  confirm they match, taken from the streams where T1 bought labels wherever there is one (CSE-CIC-IDS2018 has none).
* **Main comparison, per trigger:** triggered against budget-matched periodic, which spends the same labels. Dataset
  means, exact one-sided test as H1, also two-sided, median relative change, harm check, all as in PREREG_45.
  Holm over MMD and C2ST within each reference.
* **Also reported:** against frozen, fixed periodic (2,500 labels) and T1. These differ in labels, so labels
  stand beside every number and no gain is attributed to timing from them.
* Labels, retrains, streams with no purchase, recovery delay, false alarms per 10,000 benign, misses per 1,000 attacks.
* No trigger is recommended from cost. A trigger that beats T1 but not its own budget-matched periodic is read as "more
  labels", not "better timing".

| Outcome (fixed now) | Reading |
|---|---|
| Neither MMD nor C2ST separates, with either reference | The limitation extends to the tested distribution-based triggers, not to all detectors |
| MMD or C2ST separates and KS with the same reference does not | Joint or learned monitoring adds something here |
| KS with R1 separates and T1 does not | The reference, not only the KS average, limited T1 |
| Separation in 48A, no gain in 48B | Seeing distribution change does not guarantee useful retraining |
| Gain only against T1 or frozen | A label expenditure effect |

## 6. What belongs elsewhere (recommendation)

* **Second classifier: notebook 49**, as agreed. Drift scores do not use the IDS model, so 48A would not change; only 48B
  would, and mixing the two changes would blur both.
* **One or two unseen datasets: not in 48.** They are worth most as a final check with every setting frozen, separate from the
  original eight, after 49 and 70 and before the audit (71). They must pass the notebook 42 conflict rule; the four datasets that
  failed it are not candidates. They are not on the agreed roadmap, so this needs Sandesh's decision later.
* Label budget, schedules, gradual and recurring drift and the memory comparison: notebook 70, as agreed.

## 7. Limits stated in advance

Eight datasets from five labs; one setting per detector; one window size and one attack share; sudden arrivals only; testbed
data replayed under control. A null result concerns these settings. The oracle knows labels and is an indication, not a proof.
The controls exchange attack families only and do not isolate benign variation.

## 8. Checks, outputs and run time

* Before any result is used: T1 thresholds, scores, fires and purchases equal notebook 45's; control rows and folds paired;
  the KS and MMD bounds hold in every window; family part of C2ST at most 0.05; no reference row in a calibration window.
* Tests on synthetic streams (one full run, resume, each check made to fail) before hand-over. One checkpoint per stream
  and part, so a disconnected run resumes. Outputs in `results/48/`, with an independent recheck script afterwards.
* Rough estimate: 2-3 hours for 48A, mostly C2ST, and about 1 hour for 48B, on a standard Colab CPU. To be replaced by a measured
  estimate from the synthetic full run.

## References

* Gretton, Borgwardt, Rasch, Schölkopf and Smola, "A Kernel Two-Sample Test", JMLR 13, 2012.
* Lopez-Paz and Oquab, "Revisiting Classifier Two-Sample Tests", ICLR 2017 (arXiv 1610.06545).
* Rabanser, Günnemann and Lipton, "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", NeurIPS 2019.
* Schrab et al., "MMD Aggregated Two-Sample Test", JMLR 24, 2023 (several bandwidths instead of choosing one).
