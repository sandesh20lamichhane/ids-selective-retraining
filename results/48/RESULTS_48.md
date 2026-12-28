# Notebook 48: results (exploratory)

**Closed by Sandesh on 2026-12-28 after the reporting corrections listed in section 5.** No experiment was rerun and no original result changed.

Run by Sandesh on 2026-12-28 (06:05-07:28 UTC), code commit 0f79d1e, plan `design/PLAN_48.md` as frozen. Designed after notebooks 45-47 were seen. Nothing here changes
the verdict of notebook 45. All statements concern these eight datasets, streams, settings and budgets.

## 0. The run

* Complete: 40 of 40 streams in 48A and in 48B, full settings (6 + 200 calibration windows, the pre-registered forest), all nine tests passed first, no undefined
  configuration, no failed check. T1 was reproduced in all 40 streams. The frozen run of notebook 45 was reproduced in all 40, its other runs in one stream per dataset.
* Time: 73 minutes for 48A and 6 minutes for 48B, against an estimate of 5 to 9 hours. The runtime had 8 cores, not the 2 assumed. 48B needed 3.4 distinct runs per stream on
  average, not the 12 allowed for, because most streams bought few or no labels.
* `audit/48_recheck.py` recomputed thresholds, alarms, event counts, tests, bounds and retraining comparisons from the saved scores and errors with its own code: 19 of 19 checks passed. It
  cannot recompute the scores or the models, which need the datasets.

## 1. 48A: do the alarms target the new family?

80 events, each with a matched control. Alarms per 100 windows: quiet windows, and windows 10-29 of the controls.

| | Both | Real only | Control only | Neither | Quiet alarms | Control alarms | Lead measure: median (mean) | Holm p | Real above control, median of 8 datasets |
|---|---|---|---|---|---|---|---|---|---|
| T1 (notebook 45) | 15 | 1 | 0 | 64 | | | | | |
| KS, R0 | 15 | 1 | 0 | 64 | 1.00 | 2.75 | 0 (0.01) | 1 | 0.47 |
| KS, R1 | 15 | 0 | 0 | 65 | 1.25 | 3.25 | 0 (0.00) | 1 | 0.70 |
| MMD, R0 | 13 | 0 | 1 | 66 | 1.25 | 2.88 | 0 (-0.01) | 1 | 0.53 |
| MMD, R1 | 13 | 1 | 1 | 65 | 1.25 | 3.00 | 0 (0.00) | 1 | 0.70 |
| C2ST, R0 | 15 | 1 | 0 | 64 | 1.25 | 3.88 | 0 (0.01) | 1 | 0.48 |
| **C2ST, R1** | 18 | **17** | 1 | 44 | 1.75 | 4.88 | 0.05 (0.20) | 0.375 | **1.00** (range 0.98-1.00) |

* **Five of the six configurations behave like T1:** alarms in real and control alike. No evidence shown for any configuration after Holm.
* **C2ST with the mixed reference is the exception in effect size.** Its score was above the control score in 99.5% of the 800 window pairs, in every dataset. But this rarely
  crossed the threshold: 14 of its 17 real-only events are in the two Ben-Gurion datasets (Kitsune 10 of 10, N-BaIoT 4 of 10). Without that lab the median lead measure is 0. Only four
  datasets are nonzero, so the smallest adjusted p at the first step was 0.375; the test could not have reached 0.05.
* Its false-alarm rate was also the highest, so its detection count is not a comparison at equal false-alarm rates.
* **Reference composition (R1 - R0):** the median difference in the lead measure is zero for both KS and MMD, with a change in one dataset each (KS: CTU-13, -0.1; MMD: CICIDS2017, +0.1). For C2ST it is above 0 in 4 datasets,
  equal in 3 and below in 1 (median 0.05, mean 0.19), but see the saturation of R0 below. The threshold-free medians rise from 0.47 to 0.70 (KS), 0.53 to 0.70 (MMD) and 0.48 to 1.00 (C2ST).
* **Threshold saturation of C2ST (exploratory, found by Sandesh).** An alarm needs a score strictly above the threshold, and an AUROC cannot exceed 1.

  | | Threshold 0.99 or higher | Threshold exactly 1 | Highest threshold |
  |---|---|---|---|
  | C2ST, R0 | 21 of 40 streams | 11 of 40 (Kitsune 5, N-BaIoT 3, UNSW-NB15 2, 5G-NIDD 1) | 1 |
  | C2ST, R1 | 21 of 40 streams | 0 of 40 | 0.99905 |

  In 11 streams (27.5%) C2ST with R0 could therefore never raise an alarm. This holds for the whole stream, because the threshold is calibrated once and is not recalculated when the reference moves. So part of its
  silence is a limit of the calibrated score and not a sign that nothing changed. It also limits the R1 - R0 comparison: 12 of the 17 real-only events of C2ST with R1 are in these 11 streams, where R0 had no chance to alarm.
  With R1, thresholds of 0.99 or higher left at most 0.01 of room; such streams hold 16 of its 17 real-only events and also 24 of its 44 events with no alarm at all. Saturation helps to explain why
  separation in pairs and alarms can disagree; it was not tested as a cause.
* **Limits for KS and MMD, fixed reference.** All 10 windows were below the gap in 55 (KS, R0), 56 (KS, R1), 58 (MMD, R0) and 58 (MMD, R1) of 80 events. Only for these events does the bound show that the 5% family swap could not
  lift the score over the threshold in any window. Another 3, 2, 3 and 3 events had 9 of 10 windows below the gap, and no such claim is made for them: in the tenth window the control score was already above the threshold in
  2, 1, 2 and 2 of them, and the bound was inconclusive in one each. The bound held in every window.
* **Oracle (uses labels):** real only in 54 of 80 events, both in 8, neither in 18. In the 54, C2ST with R1 alarmed only in the real stream in 9. Its other 8 real-only alarms are in events where the
  oracle was not real only.
* **C2ST, R1:** the family part of the AUC change had a median of 0.028 (limit 0.05), the refit part -0.012. With identical vectors kept in one fold the share above control was 0.90 instead of 0.995.
* The control windows themselves were easy to tell from the warm-up reference: median control AUC 0.89 or higher in six of eight datasets (C2ST, R1). In Kitsune it was 0.999, so its alarms rest on
  differences of about 0.001 close to the maximum of 1. The controls cannot say whether this comes from benign traffic, the known attacks or both.

## 2. 48B: does it improve retraining?

Weighted error (10 FN + FP) / 60,000. Matched schedule: same number of purchases, evenly spaced.

| | Matched schedule minus triggered, median | Relative | Datasets lower / equal / higher error | Holm p | Mean labels | Streams without purchase |
|---|---|---|---|---|---|---|
| KS, R0 | -0.0007 | -0.2% | 2 / 2 / 4 | 1 | 325 | 28 |
| KS, R1 | -0.0046 | -1.9% | 1 / 2 / 5 | 1 | 363 | 28 |
| MMD, R0 | 0.0000 | 0.0% | 2 / 2 / 4 | 1 | 338 | 29 |
| MMD, R1 | 0.0000 | 0.0% | 2 / 2 / 4 | 1 | 363 | 29 |
| C2ST, R0 | 0.0000 | 0.0% | 3 / 4 / 1 | 1 | 400 | 30 |
| **C2ST, R1** | +0.0036 | +2.5% | 4 / 1 / 3 | 1 | 688 | 18 |

* **No configuration demonstrated a statistically supported timing advantage over budget-matched periodic retraining** (all Holm p = 1), and none meets the 10% practical benchmark. No harm flag.
* C2ST with R1 by dataset: UNSW -0.010, TON +0.025, CICIDS2017 -0.048, CSE 0.000, CTU +0.007, 5G-NIDD +0.014, **Kitsune +0.169**, N-BaIoT -0.030.
* **The matched schedule with two purchases (exploratory).** It buys at windows 9 and 19, one window *before* the new families arrive at 10 and 20. All five Kitsune streams of C2ST with R1 are such streams:

  | Kitsune stream | Matched schedule | C2ST, R1 | Error, matched | Error, C2ST R1 |
  |---|---|---|---|---|
  | 0 | 9, 19 | 11, 21 | 0.346 | 0.466 |
  | 1 | 9, 19 | 11, 21 | 0.259 | 0.080 |
  | 2 | 9, 19 | 11, 21 | 0.431 | 0.047 |
  | 3 | 9, 19 | 13, 21 | 0.260 | 0.121 |
  | 4 | 9, 19 | 11, 21 | 0.332 | 0.068 |

  This is a *potential* disadvantage of the comparator. Other schedules must be tested (notebook 70) before any part of the Kitsune gain is put down to it.
* **The median of +2.48% is fragile (exploratory).** It becomes 0.00% without Kitsune, but it is +2.48% without both Ben-Gurion datasets. It is also 0.00% without TON_IoT, CTU-13 or 5G-NIDD, and +4.96% without UNSW-NB15,
  CICIDS2017, CSE-CIC-IDS2018 or N-BaIoT. With eight datasets the median lies between two neighbours (0.00% and 4.96%), so each omission moves it to one of them. This shows an unstable median and not that Kitsune
  alone produced it. All leave-out values: `48_exploratory_leave_out.csv`.
* **Notebook 45 has the same schedule in four T1 streams:** CICIDS2017 1 and 3, Kitsune 1, N-BaIoT 0. T1 had lower error in two, higher in one and equal in one. There is no clear evidence that the schedule systematically
  favoured T1. With the difference set to 0 in these four streams, the median over datasets moves from -0.0007 to 0.0000, so the reading of notebook 45 stays. Other configurations: `48_exploratory_schedules.csv`.
* **Equal labels, other positions (exploratory).** Four streams have both the matched schedule for five purchases (4, 9, 14, 19, 24) and the fixed schedule (4, 10, 16, 22, 28), each with 2,500 labels. Errors: CICIDS2017 stream 2, 0.143 and 0.085;
  stream 4, 0.169 and 0.070; CTU-13 stream 0, 0.193 and 0.166; stream 3, 0.162 and 0.163. The fixed schedule buys *in* window 10. Positions can matter at an equal number of labels, for the fixed schedule too.
* Against frozen, C2ST with R1 had lower error in all 8 datasets (median 25%) with 688 against 0 labels. Against T1, lower in 5 of 8 (median 14%) with 688 against 338 labels. This is a label and performance trade-off; timing stays unresolved.
* Against the fixed schedule every configuration had higher error in all 8 datasets, with 325-688 against 2,500 labels.

## 2b. The sequence for C2ST with R1

| Stage | Result |
|---|---|
| Real score above control, matched window pairs | 796 of 800 (99.5%) |
| The same with identical vectors kept in one fold, ties counted half | 721 of 800 (90.13%) |
| Real-only alarm events | 17 of 80 |
| Control-only alarm events | 1 of 80 |
| Holm p, detection | 0.375 |
| Median error reduction at equal labels | 2.48% |
| Holm p, retraining | 1.000 |

A detector separated the paired streams almost perfectly and still gave little demonstrated benefit for retraining decisions. These are different measures: the first two compare a real window with its own control, which a
deployed monitor never has; the alarms compare a score with a threshold; the last two concern error after retraining.

## 3. Readings fixed in the plan (section 9)

| Outcome | Where it applies |
|---|---|
| Alarms in real and control alike, similar error: little evidence that these alarms target new families | KS and MMD with both references, C2ST with R0 |
| R1 separates better than R0: reference composition matters in this design | C2ST, in effect size; in the threshold-free measure this does not depend on the threshold, in the alarms it is mixed with the saturation of R0. For KS and MMD the threshold-free measure moved and the median lead difference was zero |
| Better separation, similar error: did not become better retraining timing under this policy | C2ST with R1 |
| Lower error only with more labels: trade-off, timing unresolved | C2ST with R1 against T1 and frozen |
| No consistent advantage | 48B as a whole. Not evidence of equivalence or universal failure |

## 4. Not to be claimed

* That C2ST with R1 is a better trigger: no adjusted p-value supports it, its alarms are concentrated in one lab, and it was one of six configurations. It is not selected for later notebooks.
* That averaging over features explains the failure of T1: MMD, which does not average feature by feature, behaved alike, and the methods differ in more than one way.
* That any detector is equivalent to another, or that no detector could work.

## 5. Corrections after Sandesh's review (2026-12-28)

Threshold saturation added; KS and MMD reference contrast reworded; the impossibility statement limited to events with 10 of 10 windows below the gap; the timing statement reworded; leave-out sensitivity, schedule alignment
and the sequence in section 2b added. Every added number was recomputed from the saved files by `audit/48_sensitivity.py`. The original tables are unchanged.
