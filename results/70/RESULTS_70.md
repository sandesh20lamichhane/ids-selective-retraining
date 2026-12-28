# Notebook 70: results (exploratory)

**Run by Sandesh on 2026-12-28, finished 14:36 UTC. Reviewed and closed by Sandesh on 2026-12-28, with the reporting corrections listed in section 10.** Code commit f852add, plan `design/PLAN_70.md` frozen at ed1e1a7. Designed after notebooks 45-49 were read. Notebook 45 stays the primary analysis. All statements concern these eight datasets, streams, settings and budgets, and the random forest.

Differences are comparator minus triggered in weighted error, (10 FN + FP) / 60,000. Above 0, triggered is better. Medians are over the eight datasets.

## 0. The run

* Complete: 40 of 40 streams in all three parts, 19,519 random forest models, about 127 minutes of computing on 8 cores. The notebook was stopped and continued: the last session found 97 of 120 parts finished and did the other 23.
* The code cells of the executed notebook are identical to the released ones. The saved results of notebooks 45, 48 and 49 were reproduced with **0 differences**, and every score in the quiet windows equals its saved value.
* `audit/70_recheck.py` recomputed schedules, errors, purchases, alarms, tests and tables from the saved counts, scores and purchases with its own code: **27 of 27 checks passed**. It cannot recompute the models or the detector scores, which need the datasets.

## 1. Main results

1. **Triggers against a typical evenly spaced schedule with equal labels:** no evidence shown for T1 (p = 0.656) or for any of the six configurations (all Holm p = 1).
2. **The schedules used so far were not typical.** (9, 19) and (4, 9, 14, 19, 24) have higher error than the mean of their shifted versions in 8 of 8 datasets, and the fixed schedule has lower error in 8 of 8. The 73% reduction of the fixed schedule becomes 59% for the mean of its own five positions.
3. **Timing matters in this design.** With 2,500 labels the worst schedule has 6.0 times the error of the best one (median of the eight ratios within datasets, 1.6 to 10.3; both chosen per stream in hindsight). The triggers show no evidence of finding the good times.
4. **Gradual and recurring drift:** no evidence of a timing advantage in either pattern. T1 alarms in the pattern and in its control alike.
5. **Memory:** no evidence shown in the sudden streams (p = 0.844). When attacks return, keeping all labels gave higher recall before new labels arrived in 8 of 8 (A) and 7 of 8 (B) datasets.

## 2. 70A: triggers against the mean of all shifted schedules

| Dataset | T1, against the offset mean | T1, against matched (notebook 45) | C2ST R1, against the offset mean | C2ST R1, against matched (notebook 48) |
|---|---|---|---|---|
| UNSW-NB15 | -0.0055 | -0.0211 | +0.0005 | -0.010 |
| TON_IoT | +0.0026 | -0.0015 | +0.0253 | +0.025 |
| CICIDS2017 | +0.0022 | +0.0243 | -0.0387 | -0.048 |
| CSE-CIC-IDS2018 | 0 | 0 | +0.0060 | 0 |
| CTU-13 | +0.0243 | +0.0149 | -0.0133 | +0.007 |
| 5G-NIDD | -0.0172 | -0.0220 | +0.0121 | +0.014 |
| Kitsune | -0.0310 | -0.0150 | +0.1054 | +0.169 |
| N-BaIoT | +0.0000007 | 0.0000 | +0.0097 | -0.030 |
| **Median** | **+0.0000004** | **-0.0007** | **+0.0078** | **+0.0036** |
| **Median, relative** | **+0.0003%** | **-0.25%** | **+4.5%** | **+2.5%** |

* **T1:** one-sided p = 0.656, two-sided 0.813, 7 nonzero datasets (smallest possible p 0.0078), Hodges-Lehmann -0.0015, interval -0.017 to +0.012. Lower error in 4 datasets (one of them by 0.0000007), equal in 1, higher in 3. No harm flag, 10% benchmark not met.
* T1 bought nothing in 28 of 40 streams, so these differences are zero by construction. In the 12 active streams it beat more than half of the offset schedules in 8 and fewer than half in 4 (median share 59%; descriptive).

| Configuration | Median, relative | Lower / equal / higher error | p | Holm p |
|---|---|---|---|---|
| KS, R0 | -0.06% | 3 / 1 / 4 | 0.711 | 1 |
| KS, R1 | +0.0003% | 4 / 1 / 3 | 0.766 | 1 |
| MMD, R0 | 0.0% | 3 / 2 / 3 | 0.781 | 1 |
| MMD, R1 | 0.0% | 3 / 2 / 3 | 0.719 | 1 |
| C2ST, R0 | 0.0% | 2 / 4 / 2 | 0.563 | 1 |
| C2ST, R1 | +4.5% | 6 / 0 / 2 | 0.230 | 1 |

* **C2ST with R1 in Kitsune:** the gain falls from +0.169 to +0.105 with the typical comparator, so a part of the notebook 48 result reflected the (9, 19) schedule and a part remains. In four of its five Kitsune streams the trigger beat 92% to 97% of the offset schedules, in the fifth 50%.
  Over all datasets there is no evidence, and in CICIDS2017 and CTU-13 its error is higher than that of the offset mean.
* **Leave-out medians, relative:** T1 0.0% without any one dataset, +0.4% without Ben-Gurion, -3.3% without CIC, 0.0% without any other lab. C2ST with R1 +2.1% or +6.8% without one dataset; +1.3% without Ben-Gurion, +7.9% without CIC, +6.8% without CTU, +2.1% without Oulu, +4.5% without UNSW Canberra.
* **Against the mean of the random schedules (no test):** T1 has the same sign in every dataset (median +0.004%); C2ST with R1 +5.5%, with the sign uncertain from the draw of schedules in CICIDS2017 and CTU-13.

## 3. 70A: the named schedules

| Schedule | Higher error than the mean of its positions | Rank in error, by dataset | Rank in coverage |
|---|---|---|---|
| (9, 19), 1,000 labels | 8 of 8 datasets, by 11% to 90% | worst of 19 in 4 datasets, 15.5 to 18 in the others | worst |
| (4, 9, 14, 19, 24), 2,500 labels | 8 of 8, by 11% to 79% | worst of 9 in 7 datasets, 8th in UNSW-NB15 | worst |
| Fixed (4, 10, 16, 22, 28), 2,500 labels | 0 of 8; lower by 5% to 72% | best of 5 in 7 datasets, second in Kitsune | best |

The matched schedules with one and four purchases were favourable or neutral (lower error than their offset mean in 8 and 7 datasets), and so was the one with three (7).

**Median error reduction against frozen, all with 2,500 labels:**

| Schedule | Reduction |
|---|---|
| Fixed (4, 10, 16, 22, 28) | 73% |
| Mean of the 9 positions of the matched spacing | 67% |
| Mean of the 5 positions of the fixed spacing | **59%** |
| Mean of the 20 random schedules | 48% |
| Matched (4, 9, 14, 19, 24) | 47% |

* The two schedules with 2,500 labels differ by 0.048 (median) in favour of the fixed one, in 8 of 8 datasets.
* About 20% of the random schedules with five purchases had lower error than the fixed schedule, and 58% had lower error than the matched one (medians).
* These ranks and position effects are measured for the random forest in the sudden streams only.
* Every row is a reduction in all 8 datasets, so the benefit of 2,500 labels does not depend on the favourable position. Its size does.

## 4. 70A: alignment and label budget (descriptive)

**One purchase, by window (median reduction against frozen):**

| Window | 0 to 8 | 9 | 10 | 11 | 14 | 18 | 19 | 20 | 21 | 24 | 28 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Reduction | -1.0% to +0.3% | +0.8% | **+39%** | +40% | +26% | +14% | +11% | **+27%** | +23% | +14% | +3% |

* The same 500 labels bring almost nothing one window before family A arrives and 39% when they are bought in its first window. From window 10 to 28 the purchase helped in 8 of 8 datasets, except window 19 (7 of 8).
* For every number of purchases, error falls with coverage and with actual exposure: the median of the datasets' correlations is -0.54 to -0.63 for coverage and -0.50 to -0.62 for exposure, and it is negative in all 8 datasets. Schedules of a stream share data, and no cause is claimed.

**Budget (median error over the eight datasets; frozen 0.243):**

| Labels | Mean of all offsets | Mean of 20 random | Matched | Best, hindsight | Worst, hindsight |
|---|---|---|---|---|---|
| 500 | 0.197 | same schedules | 0.165 | 0.103 | 0.251 |
| 1,000 | 0.145 | 0.165 | **0.202** | 0.048 | 0.247 |
| 1,500 | 0.126 | 0.145 | 0.109 | 0.063 | 0.235 |
| 2,000 | 0.112 | 0.130 | 0.089 | 0.058 | 0.218 |
| 2,500 | 0.086 | 0.121 | **0.128** | 0.043 | 0.204 |

* The mean over offsets falls with every step in all 8 datasets. Labels help. This says nothing about triggers.
* The matched schedules do not fall steadily: the error rises from one to two purchases and from four to five, because of the positions in section 3.
* At 1,000 to 2,500 labels, the mean error over the evenly spaced positions was lower than the mean over the 20 sampled random schedules in 8 of 8 datasets. At 500 labels both use the same 29 windows and are identical.
* The triggers at their actual spending: T1 0.192 with 338 labels, C2ST with R1 0.157 with 688 labels. Each has a different budget, so these are not comparisons of timing.
* The arrivals are at windows 10 and 20 in every stream. Which positions are good is a property of this design and is not a recommendation for practice. The best and worst schedules are chosen in hindsight for each stream.

## 5. 70B: gradual and recurring drift

**Matched periodic minus triggered, T1 (Holm over the two patterns).** The comparator here is the original matched schedule, not the offset mean of section 2.

| Pattern | Median, relative | Lower / equal / higher error | p | Holm p |
|---|---|---|---|---|
| Gradual | -0.4% | 2 / 2 / 4 | 0.922 | 1 |
| Recurring | -0.7% | 2 / 2 / 4 | 0.719 | 1 |

* **Six configurations:** all Holm p = 1 in both patterns. Medians, relative: gradual -0.4% to -9.1%, recurring 0.0% to -3.3%. No 10% benchmark is met.
* **One harm flag: MMD with R1, gradual.** Higher error than the matched schedule in all 6 nonzero datasets, median -6.3%, two-sided p = 0.031, interval -0.024 to -0.00003. This p is not corrected. A supplementary Holm adjustment over the six two-sided tests of the pattern, which was not planned, gives 0.1875. It is separate from the planned one-sided test of a benefit, whose Holm p is 1. The flag is therefore reported as a potential disadvantage and not as established harm.
* Against the offset mean of the same number of purchases (no test), medians are between -1.5% and +0.6% (gradual) and between -4.8% and +3.8% (recurring).
* T1 leave-out medians are between -3.2% and 0.0% (gradual) and between -2.5% and 0.0% (recurring).

**Alarms against the matched controls, main rule:**

| Trigger, pattern | Events | Both | Real only | Control only | Neither |
|---|---|---|---|---|---|
| T1, gradual | 80 | 15 | 1 | 0 | 64 |
| T1, recurring | 160 | 16 | 4 | 2 | 138 |
| C2ST R1, gradual | 80 | 18 | 17 | 1 | 44 |
| C2ST R1, recurring | 160 | 25 | 28 | 2 | 105 |

* **T1:** little evidence that its alarms target gradual or returning families. In most events there is no alarm at all.
* **C2ST with R1** has more alarms in the pattern only, but 14 of 17 (gradual) and 24 of 28 (recurring) are in the two Ben-Gurion datasets, 30 of the 45 in Kitsune alone. This is the picture of notebook 48.
* The strict alarm rule changes nothing in the gradual pattern and at most 3 of 160 events per trigger in the recurring one. No reading changes.
* An alarm at a return is a change against the current reference and does not mean that the family was recognised. C2ST with R0 could not alarm in 11 streams.

**Labels.** T1 against frozen: median reduction 1.0% (gradual) and 0.1% (recurring) with 338 labels. The fixed schedule against frozen: 77% and 76% with 2,500 labels, in 8 of 8 datasets. T1 has higher error than the fixed schedule in 8 of 8 datasets in both patterns, with far fewer labels. The other positions of the fixed schedule were not run in these two patterns, so nothing is known about how favourable its position is there.

The gradual pattern changes speed and exposure together (550 B rows, 450 known rows added), so it does not isolate the speed of arrival. No statement is made that the patterns differ.

## 6. 70C: memory under the fixed schedule

**Sudden streams, newest labels only minus all labels:** median +0.0002 (+0.3%), two-sided p = 0.844, 8 nonzero datasets, interval -0.0083 to +0.0014. **No evidence shown that retention matters there.** By dataset from -15% (Kitsune, newest only is better) to +5% (UNSW-NB15).

**Recurring streams (descriptive, no test), medians over datasets:**

| Period | Recall, all | Recall, newest only | Recall, frozen | Error, all | Error, newest only | Higher recall with all |
|---|---|---|---|---|---|---|
| A returns, before new labels (20-22) | 0.96 | 0.59 | 0.40 | 0.048 | 0.210 | 8 of 8 |
| B returns, before new labels (25-28) | 0.93 | 0.58 | 0.52 | 0.053 | 0.236 | 7 of 8 |
| A returns, after new labels (23-24) | 0.98 | 0.97 | 0.40 | 0.017 | 0.020 | 6 of 8, 1 equal |
| B returns, after new labels (29) | 0.94 | 0.92 | 0.50 | 0.032 | 0.040 | 5 of 8, 3 equal |
| Whole stream | 0.92 | 0.80 | 0.61 | 0.057 | 0.122 | 8 of 8 |

* **Keeping labels helped before new labels arrived, in this design.** The median paired gain in recall is 0.36 (A) and 0.33 (B). The exception is N-BaIoT at the return of B, where both arms have recall of about 1.00. After new labels arrive the arms are close.
* About 25 purchased rows of the returning family stood behind this (a mean of 26 for A and 24 for B, against 0 in the other arm).
* The arm that keeps everything also trains on more rows (12,500 against 11,500, then 13,000 against 11,500). This is the operational effect of keeping labels and not a pure effect of forgetting.
* Section 5 of `design/PLAN_70.md` gives the reason for the two settings: family A never returns in the sudden streams, so those streams cannot measure the effect of keeping its labels on recognising it when it returns. Dropping labels can still change errors on other traffic. The two results are not a test of a difference between the patterns.

## 7. Readings fixed in the plan (section 7)

| Outcome | Applies |
|---|---|
| T1 not better than the offset mean | **Yes.** No evidence that T1 times purchases better than a typical evenly spaced schedule. Not equivalence |
| Error of (9, 19) above the mean of its offsets in 5 or more datasets | **Yes, 8 of 8.** For two purchases the matched schedule was unfavourable. Comparisons with such streams, including Kitsune in notebook 48, partly reflect the comparator |
| Fixed schedule below the mean of its offsets in 5 or more datasets | **Yes, 8 of 8.** 59% is quoted beside the 73% wherever the fixed schedule is discussed |
| (4, 9, 14, 19, 24) above the mean of its offsets | **Yes, 8 of 8.** Comparisons with five purchases partly reflect an unfavourable comparator |
| Large spread at an equal budget | **Yes.** Timing matters in this design, whether or not an alarm finds the good times |
| Error falls with the budget | **Yes for the offset mean. Not for the matched schedules,** because of their positions |
| 70B: alarms in pattern and control alike | **Yes for T1** |
| Main and strict alarm rule disagree | No reading changes |
| Advantage in one pattern only | None in either pattern |
| 70C, returns: higher recall with all labels in most datasets | **Yes, 8 and 7 of 8** |
| 70C, sudden: p of 0.05 or more | **Yes.** No evidence shown |

## 8. What this changes for the earlier notebooks

* **No earlier result or conclusion about the triggers changes.** The unfavourable comparator worked in favour of the triggers in the streams with two and five purchases, and with a typical comparator there is still no evidence of an advantage. For one, three and four purchases the matched schedule was favourable or neutral, which worked against them.
* T1 had the (9, 19) comparator in 4 streams. Its CICIDS2017 gain falls from +0.0243 to +0.0022 with the offset mean, and its Kitsune loss grows from -0.0150 to -0.0310.
* The fixed schedule: every place that gives the 73% for the sudden streams and the random forest (notebooks 45 to 49) should also give the 59%. The 72% for gradient boosting in notebook 49 has no such counterpart, because 70A uses the random forest only.

## 9. Not to be claimed

* That T1 times purchases as well as a typical schedule, or that triggers never help. No equivalence was tested, and at most 7 datasets can be nonzero.
* That timing does not matter. It matters strongly in this design.
* That buying at the start of a new family is a usable policy. The arrival is known only in hindsight.
* That gradual or recurring drift is easier or harder than sudden drift, or that memory matters only when attacks return.
* That 70B or 70C are new independent evidence. They use the rows of the same streams again.

## 10. Closure and reporting corrections

Closed by Sandesh on 2026-12-28 after a separate rerun of `audit/70_recheck.py` (27 of 27) and a recalculation from the window counts. No rerun of the experiment is needed. **No result file and no reading changed.** The first version of this report is commit 7f3c363. Corrected on 2026-12-28, each point checked against the saved files:

| Section | Before | Now |
|---|---|---|
| 1 | "about 6 times the error" without the calculation | The median of the eight worst-to-best ratios is 5.97. The ratio of the two medians in the table of section 4 is 4.72, which is a different statistic |
| 4 | Evenly spaced better than random "at every budget" | At 1,000 to 2,500 labels. At 500 labels the two are identical |
| 5 | The fixed schedule "keeps its favourable position" in gradual and recurring drift | Removed. One of its five positions was run in those patterns, all five only in the sudden streams |
| 5 | One Holm value for the harm flag | Marked as supplementary and kept apart from the planned one-sided test |
| 6 | Losing the labels of family A "costs nothing" in the sudden streams | Those streams cannot measure it. The same sentence stands in section 5 of the frozen `design/PLAN_70.md`, which is not edited |
