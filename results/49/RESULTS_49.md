# Notebook 49: results (exploratory)

**Run by Sandesh on 2026-12-28, finished 09:16 UTC. Reviewed and closed by Sandesh on 2026-12-28.** Code commit 358a0f5, plan `design/PLAN_49.md` frozen at a0c9ce8. Designed after notebooks 45-48 were read. Notebook 45 stays the primary analysis. All statements concern
these eight datasets, streams, settings and budgets, and two classifiers.

## 0. The run

* Complete: 40 of 40 streams, 172 schedules, 439 models per classifier, frozen settings, all tests passed first. It took 6 minutes for the streams on 8 cores.
* **Random forest replay (consistency check):** every saved total was reproduced exactly, with no difference in any part of any stream. The feasible ranges were wide in a few schedules, because many borderline rows occurred there (up to 1,619 over one stream, 5G-NIDD stream 3).
  In those schedules the ranges alone would have been a weak check, but they were not needed. Gradient boosting had no borderline rows.
* `audit/49_recheck.py` recomputed the schedules, errors, tests, tables and limits from the saved counts of every window with its own code: 21 of 21 checks passed, and three deliberately altered files were caught. It cannot recompute the models, which need the datasets.

## 1. T1, primary

Matched periodic minus triggered, weighted error (10 FN + FP) / 60,000. Above 0, triggered is better.

| Dataset | Gradient boosting | Random forest (notebook 45) | Difference |
|---|---|---|---|
| UNSW-NB15 | -0.0110 | -0.0211 | +0.0101 |
| TON_IoT | -0.0022 | -0.0015 | -0.0007 |
| CICIDS2017 | +0.0283 | +0.0243 | +0.0040 |
| CSE-CIC-IDS2018 | 0 | 0 | 0 |
| CTU-13 | +0.0155 | +0.0149 | +0.0006 |
| 5G-NIDD | -0.0382 | -0.0220 | -0.0162 |
| Kitsune | +0.0094 | -0.0150 | +0.0244 |
| N-BaIoT | -0.0001 | 0.0000 | -0.0001 |
| **Median** | **-0.00003** | **-0.0007** | +0.0003 |
| **Median, relative** | **-0.01%** | **-0.25%** | |

* **No evidence of a timing advantage.** One-sided p = 0.531, two-sided p = 1.0 (7 nonzero datasets, smallest possible one-sided p 0.0078). Hodges-Lehmann estimate -0.00001, interval -0.019 to +0.015. No harm flag. The 10% benchmark is not met.
* Triggered was better in 3 datasets, equal in 1 and worse in 4. With the random forest it was 2, 2 and 4.
* The sign changes in Kitsune only (N-BaIoT moves from zero to almost zero). That change rests on one stream, Kitsune 1, where T1 bought in windows 7 and 9, before any new family had arrived. It cannot show that T1 found the new family.
* T1 bought labels in the same 12 of 40 streams, so the other 28 differences are zero with any classifier.

## 2. Six configurations of notebook 48, planned secondary

| | Gradient boosting: median, relative | Lower / equal / higher error | Holm p | Random forest (48B): median, relative | Holm p |
|---|---|---|---|---|---|
| KS, R0 | -0.0000, -0.01% | 3 / 1 / 4 | 1 | -0.0007, -0.2% | 1 |
| KS, R1 | -0.0011, -0.4% | 2 / 1 / 5 | 1 | -0.0046, -1.9% | 1 |
| MMD, R0 | +0.0000, +0.01% | 4 / 2 / 2 | 1 | 0.0000, 0.0% | 1 |
| MMD, R1 | +0.0000, +0.01% | 4 / 2 / 2 | 1 | 0.0000, 0.0% | 1 |
| C2ST, R0 | 0.0000, 0.0% | 3 / 4 / 1 | 0.75 | 0.0000, 0.0% | 1 |
| C2ST, R1 | +0.0041, +2.6% | 4 / 1 / 3 | 1 | +0.0036, +2.5% | 1 |

* **No evidence shown for any configuration**, none meets the 10% benchmark, and there is no harm flag.
* C2ST with R1, by dataset (gradient boosting; random forest): UNSW -0.000; -0.010. TON +0.034; +0.025. CICIDS2017 -0.049; -0.048. CSE 0; 0. CTU +0.008; +0.007. 5G-NIDD +0.053; +0.014. Kitsune +0.184; +0.169. N-BaIoT -0.023; -0.030. Every sign is the same.
* Its Kitsune gain again concerns five streams whose matched schedule is (9, 19).

## 3. Both classifiers side by side (descriptive, no test)

* Paired difference in absolute timing advantage, gradient boosting minus random forest: median at most 0.0003 in size for T1 and five configurations, and +0.0079 for C2ST with R1 (range -0.0009 to +0.0387). For T1 the range is -0.0162 to +0.0244.
* These are small medians with visible spread between datasets. They do not show that the timing advantage is the same for both classifiers.
* Neither classifier is better throughout: the frozen gradient boosting model has lower error in 4 datasets and higher in 4. Degraded events: 52 of 80 with the random forest, 53 with gradient boosting, 49 with both.

## 4. Sensitivity (descriptive)

* **T1, leave-out medians, relative:** 0.00% to -0.03% without any one dataset; -0.40% without Ben-Gurion, -0.41% without CIC, +1.19% without UNSW Canberra. None is near 10%.
* **C2ST with R1:** the +2.6% becomes 0.0% without any one of TON_IoT, CTU-13, 5G-NIDD or Kitsune, and +5.2% without any one of the other four; +2.6% without Ben-Gurion or UNSW Canberra, +9.0% without CIC, 0.0% without CTU or Oulu. Fragile, as in notebook 48.
* **Differences set to 0 where the matched schedule is (9, 19)**, full denominator: T1 median 0.0000 and C2ST with R1 0.0000. T1 then has at most 5 nonzero datasets (smallest possible p 0.03125 one-sided, 0.0625 two-sided). This does not estimate other schedules; notebook 70 does.

## 5. Against frozen and the fixed schedule, with labels

| Gradient boosting | Against | Median relative reduction | Lower / equal / higher error | Mean labels |
|---|---|---|---|---|
| Fixed schedule | frozen | 72% | 8 / 0 / 0 | 2,500 against 0 |
| T1 | frozen | 1.8% | 5 / 2 / 1 | 338 against 0 |
| T1 | fixed schedule | error 188% higher | 0 / 0 / 8 | 338 against 2,500 |
| C2ST, R1 | frozen | 26% | 7 / 0 / 1 | 688 against 0 |
| C2ST, R1 | fixed schedule | error 160% higher | 0 / 0 / 8 | 688 against 2,500 |

* **Gradient boosting does learn from the labels:** the fixed schedule lowers its error in all 8 datasets, so the check fixed in the plan (at least 5 of 8) is passed and 49 can speak about timing.
* The gains over frozen come with more labels, and the fixed schedule spends far more. These rows do not show better or worse timing.
* In UNSW-NB15 several triggered runs with gradient boosting had slightly higher error than frozen (T1 by 0.00001, C2ST with R1 by 0.0025).

## 6. Readings fixed in the plan (section 6)

| Outcome | Applies |
|---|---|
| T1: p of 0.05 or more, no harm, median reduction below 10% | Yes: no evidence of a timing advantage with this second classifier either. Not equivalence, and two classifiers are not all classifiers |
| A configuration passes Holm | None |
| Harm | None |
| Gradient boosting has lower error under every policy | No |
| Fewer events are degraded with gradient boosting | No, 53 against 52 |
| The fixed schedule helps in fewer than 5 of 8 datasets | No, it helps in 8 |
| Lower error only with more labels: trade-off, timing unresolved | C2ST with R1 against frozen |

## 7. Not to be claimed

* That the timing advantage is the same for both classifiers, or that the classifier does not matter. No test was made, and single datasets differ.
* That the result holds for all classifiers. Two were studied, both based on trees.
* That 49 is an independent confirmation. It uses the same streams, alarms and purchased rows as notebooks 45 and 48, so it cannot repair the small number of active T1 streams.

## 8. Closure

Closed by Sandesh on 2026-12-28 after an independent recalculation of the tests and tables from the saved counts. No result was changed and no rerun is needed. One descriptive observation from that review, checked here:

* C2ST with R1 has the same direction with both classifiers in every dataset (4 lower, 1 equal, 3 higher; median +2.48% and +2.60%). The streams, alarms, labels and purchased rows are shared, so the two results are correlated and are not independent replications.
