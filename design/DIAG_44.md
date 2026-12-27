# Notebook 44 protocol: trigger diagnostics on CIC-IoT-2023 (flood subset)

Status: committed before notebook 44 is run (2026-12-27). Sandesh chose this direction on 2026-12-27 (06:08 UTC),
after the notebook 43 pilot.

## Why this notebook exists (post-pilot, disclosed)

The pilot showed two problems:

* The v3 trigger fired 6 times in quiet periods, in 4 of 5 streams.
* In stream 3 it never fired, although the frozen model missed all 2,000 novel attacks.

The pilot also showed the policy comparison: triggered never beat budget-matched periodic (0 wins, 3 losses, 2
ties). **Every trigger change below is made after that comparison was seen**, and the paper will say so.

Working explanations, both **hypotheses until this notebook tests them**:

1. **Quiet fires:** the threshold is calibrated on benign-only windows, but quiet windows contain 5% seen-family
   attacks.
2. **Stream 3:** if the benign traffic is unchanged, a window with attack share π moves each feature's CDF by π
   times that family's distance from benign. Averaging this over all features may hide a family that differs on
   only a few features (dilution). Alternatively, the family may look benign on every feature. Then no marginal
   monitor could see it, even though the classifier fails on it.

## Triggers (roles fixed now; this notebook does not choose or tune any of them)

| Trigger | Score | Calibration windows | Role in notebook 45 |
| --- | --- | --- | --- |
| T0 original | mean of per-feature KS | benign-only (as notebook 43) | robustness |
| T1 recalibrated | mean of per-feature KS | matched to quiet traffic | **primary** |
| T2 sensitive | mean of the k largest per-feature KS, **k = max(3, ceil(0.10·p)), at most p** | matched to quiet traffic | secondary (in the Holm set) |

* **k by dataset:** 4 for CIC-IoT (38 features); 3 for any dataset with up to 30 features (for example CTU-13
  with 19); 13 for TON_IoT (124). The rule is fixed now. No other k is tried.
* **Matched calibration:**
  * Each calibration window = (2,000 − n) benign rows from the calibration pool + n seen-family rows from the
    stream's warm-up data. Here n = round(π·2,000), and π is the stream's design prevalence.
  * Both sources exist before monitoring starts. No monitored window and no label from a monitored window is
    used.
  * The threshold = max(largest disjoint-window score, 0.999 quantile of 200 random windows), exactly as v3.
* **Everything else is unchanged and shared:**
  * the starting reference (warm-up benign rows);
  * 2 consecutive exceedances to fire;
  * the reference moves to the window that fired;
  * at most 5 purchases;
  * no purchase after window 28.
* **Code:** `src/paper2/triggers.py`. T0 reproduces `tau_v3` exactly (checked on test data before this commit).

## Data

The 5 CIC-IoT-2023 flood streams from notebook 42. The 8 primary datasets are not opened.

* **5% prevalence:** the saved streams as they are.
* **2% prevalence:** each window keeps its first 40 attack rows and its 1,900 benign rows. It gets 60 extra benign
  rows.
* **10% prevalence:** each window keeps its 100 attack rows and 1,800 of its benign rows. It gets 100 extra rows of
  the same attack family.
* **Extra rows:** drawn (seed 44) from CIC-IoT flood rows that appear in no notebook 42 stream and not in the
  calibration pool. Window size stays 2,000.
  If a family has too few such rows, the rest come from the same family's rows in *other* streams, never from
  the stream itself or the calibration pool. The notebook counts and reports them. This is acceptable here
  because no model is trained on them.
* **Unchanged across prevalences:** the warm-up data and the calibration pool. The matched calibration uses the
  matching π.

## Outcomes (per trigger, prevalence and stream; pooled over the 5 streams)

1. Quiet windows (0-9): exceedances and fires per 100 quiet windows.
2. **Detection of each novel family** (10 events per prevalence: families A and B in 5 streams):
   * detected if the trigger fires within the family's 10 windows (A: 10-19, B: 20-29);
   * detection delay = first fire − onset;
   * missed events.
3. Budget: was a purchase still available at the first fire after each onset? Was the budget used up before
   window 20?
4. **Feature-level KS distribution** (5% only): per-feature KS per window, saved, and summarised as the window's
   mean, top-k mean and maximum.
5. **Trigger relevance**, using labels only afterwards (5% only):
   * Fit the frozen warm-up model (the same random forest).
   * For each window, compute its cost (10·FN + FP)/2,000 and recall.
   * Using a fixed reference (warm-up benign, so fires do not matter), report:
     * the per-stream Spearman correlation between the T1 and T2 scores and the frozen cost;
     * the AUROC of each score for windows where frozen recall is below 0.8.
   * This compares no policies and fits no retrained model.
6. **Test of the stream 3 explanation** (5% only):
   * For every novel family, compute per-feature KS between that family's rows and the warm-up benign rows,
     giving D_j for each feature.
   * Report the mean, top-k mean and maximum of D_j.
   * Report the predicted window shift π·D next to each trigger's margin, threshold − mean score of its own disjoint
     calibration windows.
   * Reading guide, set in advance:
     * max D_j ≥ 0.5 while the mean-KS window score stays under the threshold, with T2 detecting it, supports
       dilution;
     * max D_j < 0.2 supports "the family looks benign on every feature" (the classifier degrades without
       visible input drift);
     * anything in between is reported as unresolved.
7. Missing values: the number of NaN cells in the stream rows. This tells us whether the pilot's imputation
   mismatch could have mattered.

## What the results may and may not change

* **No retraining policy is run.** No cost comparison between policies is computed.
* The trigger roles above stay fixed whatever the results.
* **If T1's quiet fire rate at 5% exceeds 5 per 100 quiet windows,** or T1 misses more than half the family
  events at 5%, the result goes to Sandesh before `PREREG_45.md` is frozen. Nothing is changed automatically.

## Other post-pilot corrections (in the same commit)

* **No purchase after the last useful window,** for every policy: no purchase at window t if t + delay > 28.
  * In the pilot this wasted the fixed schedule's 5th purchase (window 29) in every stream, and the random-time
    purchase at window 29 in stream 1. Budget-matched periodic never bought at 29, and triggered never fired at
    29 with budget left.
  * The fixed schedule becomes "every 6 windows, ending at the last useful window": windows 4, 10, 16, 22 and 28.
  * Random-time draws from windows 0-28. Full-label buys windows 0-28 (58,000 labels).
* **Missing values:** the warm-up medians fill NaN (from ±inf) in every detector and in every KS statistic,
  as `PREREG_44.md` had said.
  * The pilot refitted medians at each retrain and used 0 in the KS statistic.
  * CIC-IoT flood has 67 NaN cells in 1,249,537 rows × 38 features, so the effect on the pilot can only be tiny.
    Outcome 7 gives the exact count in the stream rows.

## Notebook numbering (run order)

43 pilot (done), **44 trigger diagnostics**, 45 main experiment (`PREREG_45.md`, renamed from the `PREREG_44.md`
draft), 46 robustness, 47 final audit.
