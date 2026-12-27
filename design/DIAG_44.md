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

## Addendum, run 2 (2026-12-27, after run 1's results were seen)

Run 1 showed that detection did not change between 2%, 5% and 10%. Window-to-window variation in benign traffic
dominated the scores. The 20% and 40% levels were added only after seeing this, and the paper will label them as
added later.

* **Added prevalences:** 20% and 40%. Everything else stays as in the protocol above: the same triggers, roles,
  calibration, seeds, outcomes and flags. The 2-10% replays are recomputed and should match run 1.
* **Why higher prevalence could help:** quiet windows carry the same attack share, so the score against benign
  rises before and after the drift alike. What a higher share amplifies is the difference between the novel and the
  seen family, about π·KS(novel, seen) per feature.
* **Added diagnostic:** for each family event, the per-feature KS between the novel family's rows and the warm-up
  seen-family rows (mean, top-k and maximum). π times that distance is reported next to each trigger's margin at
  every prevalence.
* **Reading guide, set in advance:**
  * If the triggers start detecting events reliably (at least 8 of 10) once π·KS(novel, seen) exceeds their margin,
    that supports this explanation.
  * If they stay near run 1's rate even when π·KS(novel, seen) clearly exceeds the margin, benign variation is the
    limit.
* **Matched null streams (added on Sandesh's request):** each stream is replayed again at every prevalence. Windows
  10-29 keep the seen family (unused rows of it), with the same benign rows, so no new family arrives. Fires there
  are chance "detections". For each trigger and prevalence, the null count is reported next to the real count.
* **Benign-only variability (added on Sandesh's request):** at 5%, each window's own 1,900 benign rows are scored
  against the warm-up reference. They are compared with the 1,900-row consecutive blocks of the benign
  calibration pool. Reported: mean, SD and range, and the share of stream windows above the largest calibration
  block.
* **Rows:** at 40% a window has 800 attack rows. Rows drawn from other streams are counted by family. If even
  those run out, the notebook stops; it never reuses a row within a stream.
* **Output:** `results/44/run2/`.

### Corrections to the explanation of run 1 (2026-12-27)

* **Calibration.** In run 1 the disjoint calibration windows, which are consecutive blocks of the calibration pool,
  set T1's threshold in all 5 streams at 5% and 10%, and in 4 of 5 at 2%. The earlier statement that "random mixes
  understate the variation" was therefore wrong for T1. The working hypothesis is now different. The 6
  consecutive blocks come from one stretch of time, the last 12,000 benign rows, and may vary less than the
  monitored windows, which come from other stretches. The benign-only variability diagnostic tests this.
* **Exceedance rates.** The figures first quoted as "28% of quiet windows against 23-25% of drift windows" were
  T1's fixed-reference rates pooled over 2%, 5% and 10%, not 5% alone. At 5%, T1 exceeds its threshold in:
  * operationally (moving reference): 38% of quiet windows and 41% of drift windows;
  * against the fixed warm-up reference: 30% of quiet windows and 27% of drift windows.
  The conclusion stands: drift windows do not exceed the threshold clearly more often than quiet ones.

### Capacity of the primary streams at other prevalences (for notebook 46; checked from notebook 42's counts)

* **2% and 5%:** all 40 primary streams fit without reusing attack rows.
* **10%:** 3 streams do not fit. Each needs 2,000 rows of its second novel family:
  * UNSW-NB15 stream 3, shellcode (1,511 rows);
  * TON_IoT stream 3, MITM (1,052 rows);
  * 5G-NIDD stream 3, ICMP flood (1,155 rows).
* **The matched 2/5/10% sensitivity analysis** therefore uses the 37 streams that fit at all three levels. The
  dataset stays the unit.
* **1%** was not adopted. At 1%, CTU-13 lacks benign rows for 5 streams (69,400 per stream plus 12,000 for
  calibration).

### Run 2 execution note (2026-12-27, 15:10 UTC)

* The first run 2 attempt in Colab was lost after about 3 hours to a disconnect. Nothing was saved, because results
  were written only at the end. The time went on scipy's exact KS p-value, which the triggers never use.
* `src/paper2/triggers.per_feature_ks` now computes the same statistic directly, about 100 times faster. A check
  in the notebook compares it with scipy on real windows, and another asserts that the 2%, 5% and 10% replays
  reproduce run 1 exactly: the same fires and exceedances, with score differences at rounding level.
* Results are checkpointed per prevalence and stream, and the notebook resumes from them.
* Output moves to `results/44/run3/`, so a copy of the older version still running cannot overwrite it.
* Measurements, seeds, triggers and rows are unchanged.

### Correction: missing-value handling (found by Sandesh, 2026-12-27 15:12 UTC)

* **The bug.** `warmup_medians` returned 0 for *every* feature whenever the warm-up rows had no NaN at all. A NaN
  that appeared later in the stream was then filled with 0, not with the warm-up median. So the statement above
  ("warm-up medians fill NaN everywhere") was not true for those streams.
* **Affected runs:**
  * Notebook 43, the pilot: the detectors used training-data medians only when the training data had a NaN, and 0
    otherwise. The KS statistics always used 0.
  * Notebook 44 run 1, and both run 2 builds: 0 whenever the stream's warm-up had no NaN.
* **Size of the effect.** CIC-IoT-2023 flood has 67 NaN cells in 1,249,537 rows. Sandesh's independent replay with
  correct medians changed 5 threshold crossings, 3 fires and 3 purchases, all for T1 at 2% in stream 2. No decision
  at 5% changed.
* **Fix.** In commit 53bae68, `warmup_medians` takes the median of the warm-up rows, ignoring NaN, and uses 0
  only for a feature that is NaN in every warm-up row. `runner.py` uses the same function, so notebook 45
  inherits the fix.
* **Results are kept for both versions.** The historical preprocessing (run 1) and the corrected one are kept in
  separate output folders. The run-1 identity check applies only to the historical preprocessing.
* **KS precision.** `per_feature_ks` now computes in float64 throughout. Some scipy versions return the statistic
  in float32 for float32 input, so agreement with scipy is to about 1e-7, not bit-for-bit.

## Run 3 result (2026-12-27, 15:21-15:31 UTC, code 53bae68)

Run 3 finished. The disconnect Sandesh saw came after the last output was written (44_meta.json, 15:30:50 UTC); every checkpoint and output file is in Drive. The mandatory historical replay passed (the corrected section only runs after that assert). Small result files are in results/44/run3_corrected; per-window and per-feature files stay in Drive (results/44/run3_corrected, run3_historical).

- **Missing-value correction.** Decisions change in one place only: T1, 2%, stream 2 (5 exceedances, 3 fires, 3 purchases). That matches Sandesh's count exactly. Elsewhere 1-8 window scores move, with no change in exceedance, fire or purchase. Run 1's 2/5/10% summaries are unchanged.
- **Real vs matched null streams (no novel family).** At 2% and 5% the triggers flag about as many "events" in null streams as in real ones (T1: 6 vs 6 at 2%, 7 vs 6 at 5%; T2: 5 vs 5 at both). So at the main prevalence, detections cannot be told apart from benign variation. Separation starts at 10% and is clear at 20-40% for T0 (9 vs 1 at 40%) and T2 (8 vs 0), but not for T1 (1 vs 1 at 40%). T1's quiet-matched calibration puts seen-family rows into the threshold, so as prevalence grows its threshold grows with it.
- **Novel vs seen.** The expected shift in the mean-KS score from swapping seen rows for novel ones is about π times the novel-vs-seen distance: 0.004-0.028 at 5%. T1's margin above calibration is 0.004-0.012. ddos-syn_flood is almost identical to the seen families (mean KS 0.02).
- **Benign variability.** In streams 0 and 1 the benign window score SD is 0.04-0.08, against 0.007 across calibration blocks. 3-47% of benign-only stream windows score above the calibration maximum. The calibration pool understates the stream's benign variation.
- **Relevance.** Unchanged: Spearman 0.02, AUROC 0.39 for windows where the frozen model degraded.
- **Flags.** T1 quiet fires 12 per 100 at 5% (> 5): flagged. T1 misses more than half the events at 5%: not flagged.

Trigger roles stay as locked (T1 primary, T2 secondary, T0 robustness). These results are reported as findings and are not used to change the triggers.
