# Pre-registration, notebook 45 (Paper 2 main experiment)

(Drafted as `PREREG_44.md`. It was renamed on 2026-12-27 when the trigger diagnostics became notebook 44.)

**Status: FROZEN on 2026-12-27.** Sandesh approved the design, trigger roles, calibration, controls and hypotheses
on 2026-12-27 (16:13 UTC), subject to four statistical corrections (exact tie handling, two-sided floor, missing
values, paired denominator), which are made in this version and tested in `tests/test_stats.py`. Notebook 44 run 3
results are in `design/DIAG_44.md` (commit 62edd40). The commit that adds this status line is the pre-registration
commit; its hash goes into notebook 45 before any model that compares policies is
fitted. After freezing, any change is recorded as a dated addendum with its own commit and is never edited in
place. The full rationale is in `design/DESIGN_42.md`. If the two texts disagree, this file governs.

## 1. Data (fixed by notebook 42 run 2, commit 43952a0)

* Primary: 8 datasets from 5 labs, with 5 streams each from the saved indices `results/42/streams/*.parquet`.
  * UNSW Canberra: UNSW-NB15, TON_IoT.
  * CIC: CICIDS2017, CSE-CIC-IDS2018.
  * CTU Prague: CTU-13.
  * Oulu: 5G-NIDD.
  * Ben-Gurion University: Kitsune, N-BaIoT.
* Notebook 45 checks each stream file against the sha256 prefixes saved in `results/42/42_meta.json` before it runs.
* Not run in notebook 45: CIC-IoT-2023 flood (robustness, notebook 46). Edge-IIoTset, HIKARI-2021, LITNET-2020
  and CIDDS-001 are reported in the data audit only.

## 2. Policies (code `src/paper2/runner.py` and `src/paper2/triggers.py` at the commit pinned in notebook 45)

* Common settings:
  * Warm-up model: a random forest (100 trees, max_depth 12, seeded), fitted on 10,000 benign rows plus 1,000
    seen-family rows.
  * Missing values (from ±inf) are filled with the warm-up medians, fixed for the stream, in every model and every
    KS statistic.
  * No purchase is made at a window t with t + delay > 28, because it could not change an evaluated prediction.
  * Each retrain buys 500 labels, drawn uniformly from the window just seen. The budget is 2,500 per stream.
  * Memory: the warm-up data plus all purchased labels, unless stated otherwise.
  * Labels arrive with no delay.
* **Triggers** (`design/DIAG_44.md`):
  * T1, primary: the mean of per-feature KS statistics against the warm-up benign rows. Its threshold is
    max(max of disjoint calibration windows, the 0.999 quantile of 200 random calibration windows). The
    calibration windows copy the quiet traffic: benign calibration-pool rows plus warm-up seen-family rows, at the
    design prevalence.
  * T2, secondary: the mean of the k largest per-feature KS statistics, k = max(3, ceil(0.10·p)), at most p. It is
    calibrated like T1.
  * T0, robustness: the original v3, the same as T1 but calibrated on benign-only windows.
  * All three fire after 2 consecutive exceedances. After a fire, the reference moves to the window that fired.
* **Periodic, budget-matched (primary comparator):** the same number of purchases as the trigger being tested, at
  windows round((j+1)·30/(n+1)) − 1. There is one such comparator per trigger. It is retrospective.
* **Periodic, fixed schedule (S2):** buys every 6 windows, ending at the last useful window (no delay: 4, 10, 16,
  22, 28), until the budget is used.
* **Random-time (S3):** the same number of purchases as T1, at windows drawn uniformly from 0-28, seed + 1.
* **Triggered, replace memory (S4):** keeps the warm-up data plus only the newest purchase.
* **Full-label cumulative (S1):** retrains after every window 0-28 on all labels seen so far (58,000 labels).
* **Frozen:** reference only.

## 3. Primary hypothesis and test

H1: T1-triggered retraining has lower cost-weighted error, (10·FN + FP)/flows over the 30 monitored windows, than
budget-matched periodic retraining.

* **Statistic:** d_i = mean over 5 streams of (C_periodic − C_triggered) for dataset i, i = 1…8. It is computed
  exactly from integer counts: d_i = Σ_streams [(10·FN + FP)_periodic − (10·FN + FP)_triggered] / (5 × 60,000),
  as a fraction, before any division into floats (section 3a). The same applies to every cost comparison
  (S2-S5, T0 robustness), and to the 4-stream datasets in the matched prevalence analysis.
* **Test:** exact one-sided Wilcoxon signed-rank (`alternative='greater'`, zeros dropped), α = 0.05.
  * The smallest attainable one-sided p is 1/256 if no difference is zero, and 2^−m with m non-zero differences
    (section 3a).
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

## 3a. Exact test rule (H1, S1-S5 and every descriptive signed-rank test; code `src/paper2/stats.py`)

* **Exact inputs.** Cost differences are passed as exact fractions built from integer weighted-error counts
  (`cost_differences`), so equal differences stay tied. Other inputs that are floats (S1's balanced-accuracy
  differences, diagnostic rates) are rounded to 12 decimal places, by magnitude and identically for both signs,
  before zeros and tied magnitudes are identified.
* **Counts.** n = number of finite observed dataset differences, zeros included; m = number of non-zero
  differences. Every test reports n, m, the number of zeros, and the number of missing datasets separately.
* **Missing and non-finite values.** A NaN or infinite value passed to a test stops it with an error. Documented
  undefined diagnostic values (section 5a) are removed and counted before the call. A missing primary outcome
  (H1 or S1-S5) stops the analysis for investigation; it is never dropped silently.
* **Test.** Zeros are dropped. The m non-zero |d| are ranked; tied values get their average rank. All 2^m sign
  patterns are enumerated. The one-sided p is the share of patterns whose positive-rank sum is at least the
  observed one (or at most it, for the other direction). The two-sided p is min(1, 2 × the smaller one-sided p).
* **Edge cases.** m = 0 with n > 0: p = 1. n = 0: the test is reported as unavailable.
* **Attainable floor (raw, before Holm).** One-sided 2^−m; two-sided min(1, 2^(1−m)). With 8 datasets and no zeros:
  1/256 one-sided, 1/128 two-sided. Holm adjustment is applied afterwards and reported separately.
* **Assumption.** Exact enumeration assumes the 2^m sign patterns are equally likely under the null, that is,
  datasets are exchangeable units. Two labs supply two datasets each, so the lab-level analysis (section 5) is
  reported as a sensitivity check; the enumeration does not remove lab dependence.
* Without ties or zeros this gives the same p as scipy's exact Wilcoxon (checked on 300 random cases, maximum
  difference 0).
* **Hodges-Lehmann estimate and exact CI** (`hodges_lehmann_exact`):
  * They are computed from the Walsh averages (d_i + d_j)/2, i ≤ j, of all n observed dataset values. Zeros are
    kept (n, not m), so dropping them cannot exaggerate the effect. The estimate is the median of the Walsh
    averages. Example: 8 observed values with 3 zeros give an interval from 8 values, while the test uses m = 5
    and its two-sided floor is 0.0625.
  * The interval is [W_(k), W_(M−k+1)] over the M = n(n+1)/2 sorted Walsh averages. k is the largest integer with
    P(W+ ≤ k−1) ≤ 0.025 under the exact no-ties signed-rank distribution for n. Its achieved coverage,
    1 − 2·P(W+ ≤ k−1), is reported as the no-ties reference coverage. With n = 8 this gives k = 4 and 96.09%.
  * If no such k exists (n ≤ 5), no finite two-sided 95% interval is reported, and harm cannot be declared.
  * When values tie, the no-ties cutoff is still used, and 96.09% is labelled as the no-ties reference coverage,
    not a guaranteed achieved coverage.
  * Checks in `tests/test_stats.py` (they include the regression cases from Sandesh's review, 2026-12-27):
    * the cutoffs match the standard tables (n = 6, 8, 10);
    * the interval equals the set of shifts that the exact two-sided test does not reject (100 random cases);
    * floors by direction for m = 8, 7, 6, 5, 0;
    * float ties: totals 1, 2, 3, 4, −5, 5, 6, 7 give W+ = 30.5 and p = 11/256 whether the inputs are integers,
      exact fractions or floats divided early;
    * NaN and infinite values are rejected;
    * zeros are kept in the interval.

## 4. Secondary tests (Holm across S1-S5, α = 0.05; each with exact p, median, Hodges-Lehmann CI)

* **S1, non-inferiority:** one-sided Wilcoxon on the margin-shifted dataset means of (BA_triggered − BA_full +
  0.01), where BA is balanced accuracy over the 30 windows. Margin 0.01; the justification is in DESIGN_42 §3.
  The test uses the shifted values. The effect and interval are reported on the unshifted scale (BA_triggered −
  BA_full, equal to the shifted HL minus 0.01), with the margin −0.01 marked.
* **S2:** C_fixed − C_triggered. One-sided, triggered better. Labels used and unused budget are reported next to
  it.
* **S3:** C_random − C_triggered. One-sided, triggered better.
* **S4:** C_replace − C_accumulate, with T1 timing. Two-sided, because no direction is predicted.
* **S5, sensitive trigger:** C_periodic(T2-matched) − C_T2. One-sided, triggered better. This is the same test as
  H1, with T2.
* **Robustness (not in the Holm set):** the same comparison with T0, the original trigger.

## 5. Sensitivity and exploratory analyses (labelled as such; no claims from them alone)

* **Unseen vectors:** H1 recomputed on rows whose exact feature vector (the notebook 42 row hash) does not occur
  in the stream's warm-up. Run in notebook 45.
* **Lab level:** Wilcoxon on 5 lab means (at least p = 1/32, so a direction check only), plus leave-one-lab-out.
* **Without the onset windows (10, 20); drift windows only:** notebook 45.
* **Notebook 46:**
  * label delay of 1 and 3 windows;
  * prevalence: a matched 2% / 5% / 10% comparison on the same 37 streams. The rule: a stream is kept only if
    every family it uses has enough rows at 10% without reusing any attack row. With the notebook 42 allocation,
    this drops UNSW-NB15 stream 3 (shellcode: 1,511 of 2,000 rows), TON_IoT stream 3 (MITM: 1,052 of 2,000) and
    5G-NIDD stream 3 (ICMP flood: 1,155 of 2,000). Notebook 46 recomputes the rule from the saved indices and
    stops if it gives a different set. Datasets stay the statistical unit (UNSW, TON and 5G-NIDD then have 4
    streams each). 1% is not run;
  * UNSW with TTL restored;
  * 250 and 1,000 labels per retrain;
  * cost ratios 1:1 and 100:1;
  * the CIC-IoT-2023 flood subset.
* **Reported for every policy:** labels, unused budget, retrains, fit seconds, recovery delay, false alarms per
  10,000 benign, misses per 1,000 attacks, and quiet-period false fires.

## 5a. Trigger diagnostics on the 8 primary datasets (descriptive; not in the Holm set; no claim of benefit)

These repeat the notebook 44 measurements on all 40 primary streams at 5%, from the trigger scores that notebook
45 already computes. The definitions are fixed here, before notebook 45 runs.

* **Event:** the arrival of a novel family (A at window 10, B at window 20). There are 80 events, 2 per stream.
* **Detected:** the trigger fires in windows o to o+9, where o is the event's onset window. **Missed:** no fire in
  that span. **Detection delay:** first fire − o, in windows, for detected events.
* **Detected with budget left:** detected, and the fire leads to a purchase (budget not used up, and t + delay ≤
  28).
* **Budget exhausted before B:** all 5 purchases are made before window 20.
* **Quiet fires:** fires in windows 0-9, per 100 quiet windows.
* **Degraded window:** a window where the frozen warm-up model's recall on attack rows is below 0.8. This is the
  rule notebook 44 used, kept so the two notebooks are comparable. A rule based on frozen cost (quiet median plus
  3 MAD) was rejected, because the quiet median and MAD of frozen cost were both 0 in the pilot streams, so it
  would flag any error at all. The rule uses only the frozen model, so it does not depend on any policy.
* **Relevance:**
  * per stream, the Spearman correlation between the trigger score and the frozen model's cost-weighted error
    over the 30 windows;
  * the AUROC of the trigger score for separating degraded from non-degraded windows, pooled over a dataset's 5
    streams (as notebook 44 pooled its 5 streams). It is left undefined if the dataset has no degraded window, or
    only degraded ones.
  * The score is computed against the fixed warm-up reference, so that the reference updates after a fire do not
    move it.
* **Dataset level:** each measure is averaged over a dataset's 5 streams (counts are summed and reported as
  rates). Results are reported per dataset and as the median over the 8 datasets, with the range. A
  dataset-level one-sample Wilcoxon of the Spearman correlation against 0 (two-sided, exact, 8 datasets) is
  reported as descriptive only.
* **Undefined correlations:** if the trigger score or the frozen cost is constant over a stream's 30 windows, the
  Spearman correlation is undefined. That stream is left out of its dataset's mean, which uses the streams where
  it is defined. A dataset with no defined stream is missing for that measure, and the descriptive Wilcoxon then
  uses the remaining datasets. The number of undefined streams and missing datasets is reported for each trigger.
* **Matched no-new-family controls (decided by Sandesh, 2026-12-27):**
  * Each of the 40 primary streams gets a control stream at 5%. It keeps the same benign rows, warm-up data, quiet
    windows, calibration and threshold. Only the novel-family attack rows in windows 10-29 are replaced, one for
    one, by unused rows of the stream's seen family, so the prevalence is unchanged.
  * "Unused" is checked on row identities, for the replacement attack rows only. Notebook 45 builds the set of
    clean-file row indices used by any of the dataset's 5 streams (from the saved indices in `results/42/streams`)
    and asserts that no replacement row is in it and that no replacement row is used twice. The benign, quiet and
    warm-up rows are shared with the real stream on purpose, so that the pair stays matched.
  * **Sampling rule, fixed before the run:** for each dataset, the unused rows of each seen family are sorted by
    clean-file row index and permuted once with `numpy.random.default_rng(42 + 1000)`. Streams are then served in
    order 0-4, and within a stream windows 10-29 in order, each taking the next rows of that permutation, without
    replacement. The number of rows per window equals the number of novel-family rows it replaces. Capacity from the notebook 42 family counts: all 8 datasets fit,
    the tightest being UNSW-NB15 fuzzers (14,000 spare) and 5G-NIDD TCP-connect scan (14,052). If the runtime
    check finds a shortfall, the control for that stream is skipped and reported. Its real stream still runs and
    stays in H1 and all policy tests; only its 2 events leave the paired comparison.
  * Control streams run the triggers only (T1, T2, T0); no retraining policy is fitted on them.
  * **Paired analysis per event** (80 events, each paired with the same onset in its control): counts of detected
    in both, real only, control only and neither; and, for events detected in both, the difference in detection
    delay (real − control).
  * **Statistical unit:** the 80 events are nested in 8 datasets and are not treated as independent. For each
    dataset, the detection rate over its real events minus the rate over its control events is the unit. Both
    rates use the same available pairs (normally 10). The pair count is reported per dataset, and a dataset with
    no available pair is unavailable for this diagnostic. It is
    reported per dataset, as the median over datasets, and with a two-sided exact signed-rank test (section 3a),
    descriptive only.
  * **Wording:** the controls estimate how often a trigger fires when no novel family arrives. They keep the
    seen-family attacks, so they do not isolate benign variation. They cannot show which individual detections
    were caused by the novel family, and the paper will not claim that they do.
* All three triggers are reported (T1, T2, T0). Nothing here selects or changes a trigger.

## 6. Error control and power (design/power_sim_42.py, 100,000 null runs)

* **False-positive rates with the 5-lab structure:**
  * one-sided: 0.046-0.053;
  * two-sided, either direction: 0.047-0.057, depending on the between-dataset share of variance.
* **Power:** 80% one-sided power needs a dataset-level effect of about 1.1-1.2 SD.
* **The pilot (notebook 43) is a feasibility check.** It informed the post-pilot choices disclosed in section 7;
  all of them were fixed before any comparison on the 8 primary datasets. Notebook 44
  (trigger diagnostics) describes trigger behaviour only. It does not choose a trigger.

## 7. Post-pilot changes (all made after the notebook 43 policy comparison was seen; disclosed in the paper)

1. The trigger threshold is calibrated on quiet-like windows (T1). The original (T0) is kept as a robustness
   analysis. The cause: 6 quiet-period fires in the pilot.
2. A second, more sensitive trigger is added (T2, top-k KS, k fixed by rule). The cause: stream 3 was never
   detected.
3. No purchase after window 28. The fixed schedule moves from 5-29 to 4-28. The cause: a purchase at window 29
   can change nothing.
4. Missing values are filled with the warm-up medians everywhere, matching this text. The pilot refitted medians
   and used 0 in the KS statistic. A second bug was found later by Sandesh: `warmup_medians` returned 0 for every
   feature when the warm-up had no missing value. It was fixed in commit 53bae68, and the KS statistic is now
   computed in float64 throughout. In notebook 44 the fix changed decisions in one place only (T1, 2%, stream 2:
   5 exceedances, 3 fires, 3 purchases). Notebook 45 pins a commit that contains the fix.
5. Notebook numbers: 44 is now the trigger diagnostics; the main experiment is 45, robustness 46 and the final
   audit 47.

6. Notebook 44 findings (seen before this draft was frozen; they change no trigger, threshold or test):
   * At 2% and 5% prevalence, the triggers flag about as many events in matched control streams (no novel family)
     as in real streams. At 5%, T1 fired in 7 of 10 real events and 6 of 10 controls; 6 events fired in both, and in
     2 of those the real alarm came earlier (stream 1 A: 1 vs 7 windows; stream 4 A: 2 vs 9). At the main
     prevalence, T1 detections are not clearly separated from firing without a novel family. The controls keep
     seen-family attacks, so this does not isolate benign variation, and it does not establish causation.
   * T1 quiet-period fires are 12 per 100 quiet windows at 5% (flagged, above 5).
   * At 20-40%, T0 and T2 separate real from control events; T1 does not. One possible explanation is that T1's
     calibration includes seen-family rows, so its threshold rises with prevalence. 20% and 40% are CIC-only diagnostic levels, added after run 1.
   * Benign-only window scores vary within a stream far more than across calibration blocks (SD 0.04 vs 0.007 in
     streams 0 and 1), so the calibration pool understates benign variation.
   * The trigger roles (T1 primary, T2 secondary, T0 robustness) were locked by Sandesh on 2026-12-27 before
     run 3, and are kept whatever notebook 44 showed. Choosing a trigger from these results, or from retraining
     cost, is ruled out.
7. **Expectation stated before notebook 45 is run.** Given finding 6, H1 may well not be supported: if T1 fires
   mostly without a novel family, its purchase times are close to arbitrary, and it should do no better than
   budget-matched periodic retraining. Such a result is reported as "no evidence of benefit" and discussed as a
   finding about drift triggers in realistic traffic. It is not a reason to change the design.

## 8. Deviations

None yet. Any deviation will be dated and committed here before notebook 45 is run. If one is found afterwards,
it will be dated and committed with an explanation, and the paper will report it.
