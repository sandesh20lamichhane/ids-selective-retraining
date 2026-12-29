# Notebook 72: "Attempted" flows as benign in the two CIC datasets

**Status: closed by Sandesh on 2026-12-29, without changes to the results or the text below. Post hoc sensitivity analysis.** Requested after all other results were known. Notebook 45 stays the primary analysis; nothing in it or in notebook 71 was changed.

Plan `design/PLAN_72.md`, frozen at 07dfc29. Code 4751058. Run by Sandesh in Colab on 2026-12-28, about 8 minutes after the start-up tests. All 8 checks of the notebook passed. `audit/72_recheck.py` recomputed everything with separate code, also from the single predictions: 19 of 19 checks passed.

## 1. Answer

With "Attempted" flows as benign in training and evaluation, the conclusion of the study is the same: **no evidence that retraining at drift alarms beats a budget-matched periodic schedule.**

| | Original labels (notebook 45) | New labels |
|---|---|---|
| CICIDS2017, matched periodic minus T1 | +0.0243 (T1 15.3% lower error) | +0.0201 (T1 14.7% lower) |
| CICIDS2017, streams where T1 is better / equal / worse | 3 / 1 / 1 | 3 / 1 / 1 |
| CSE-CIC-IDS2018, matched periodic minus T1 | 0 (T1 bought nothing) | 0 (T1 bought nothing) |
| H1 over eight datasets: median difference | -0.0007 | -0.0007 |
| Datasets where T1 is better / equal / worse | 2 / 2 / 4 | 2 / 2 / 4 |
| One-sided p for a benefit of T1 | 0.719 | 0.844 (descriptive) |
| Two-sided p | 0.688 | 0.438 (descriptive) |
| Hodges-Lehmann estimate and interval | -0.0011 [-0.0185, +0.0122] | -0.0012 [-0.0185, +0.0101] |
| Median relative reduction | -0.25% | -0.25% |

No dataset and no stream changed its direction. The right column is descriptive and post hoc. It is in no Holm family and does not replace the left one. As stated in the plan before the run, neither support for H1 nor a formal declaration of harm was possible for any two CIC values, so the unchanged conclusion is not a passed test. What the run adds is the size and direction of the two CIC results.

## 2. Reproduction and checks

* **Original labels first:** all 70 compared items of notebook 45 (policies, thresholds, scores, alarms, purchases) were exactly equal.
* **Scoring identity:** the change 11 A - 10 M held in all 1,200 windows (10 streams, 4 policies, 30 windows).
* **What must stay:** all 18 conditions held, for example CICIDS2017 stream 1, which has no marked row, was repeated exactly.
* **Alarms:** no alarm and no purchase window moved. The threshold changed slightly in the six streams with marked warm-up rows, most in CICIDS2017 stream 2 (0.0352 to 0.0374) and CSE stream 4 (0.0656 to 0.0639). So the same rows were bought and no run with old windows was needed.

## 3. CICIDS2017 by stream

Error total = 10 FN + FP over 60,000 rows. Difference = matched periodic minus T1; positive means T1 was better.

| Stream | Attack rate, new labels | Original labels | New scoring only | New labels |
|---|---|---|---|---|
| 0 | 5.00% | 0 | 0 | 0 |
| 1 | 5.00% | +2,006 | +2,006 | +2,006 |
| 2 | 4.42% | -1,400 | -1,928 | **-3,230** |
| 3 | 2.46% | +840 | +972 | **+1,402** |
| 4 | 4.97% | +5,850 | +5,850 | +5,860 |
| Sum | 4.37% | +7,296 | +6,900 | +6,038 |

* **Scoring and training.** Scoring alone moved the sum by -396, training with the new labels by a further -862.
* **Stream 2 became worse for T1.** T1 has 58.9% more error than the matched schedule (before: 25.7%). T1's recall falls from 0.767 with new scoring only to 0.672 after retraining with the new labels, that of the matched schedule from 0.838 to 0.793. T1's purchases held 48 attack labels after the change, those of the matched schedule 73. Four warm-up labels changed as well (section 4), so the cause is not isolated.
* **Stream 3 became better for T1.** The plan had named it as the expected weak point. T1 kept only 6 of its 52 attack labels, the matched schedule 37 of 57. In the last ten windows 146 botnet rows are not marked. T1 found 94 of them, the matched schedule none. T1 also alerted on fewer marked rows (70 against 532). With the original labels the matched schedule had found 809 botnet rows, and all of them were "Attempted".
* **One stream carries the dataset.** Stream 4 contributes 5,860 of the 6,038 (97%; before: 80%). Without it the other four streams sum to +178 (before: +1,446). This split was made after seeing the results and describes only how the mean is composed.

## 4. All four policies

| | Attack rows | Recall: frozen / T1 / matched / fixed | Error total: frozen / T1 / matched / fixed |
|---|---|---|---|
| CICIDS2017, original | 15,000 | 0.527 / 0.730 / 0.681 / 0.884 | 70,958 / 40,543 / 47,839 / 17,387 |
| CICIDS2017, new scoring only | 13,109 | 0.551 / 0.753 / 0.700 / 0.897 | 59,649 / 33,502 / 40,402 / 15,010 |
| CICIDS2017, new labels | 13,109 | 0.530 / 0.734 / 0.691 / 0.894 | 62,289 / 35,033 / 41,071 / 13,994 |
| CSE, original | 15,000 | 0.411 / 0.411 / 0.411 / 0.844 | 88,372 / 88,372 / 88,372 / 23,392 |
| CSE, new scoring only | 14,953 | 0.411 / 0.411 / 0.411 / 0.845 | 88,122 / 88,122 / 88,122 / 23,186 |
| CSE, new labels | 14,953 | 0.390 / 0.390 / 0.390 / 0.844 | 91,274 / 91,274 / 91,274 / 23,369 |

Compare policies within one row only. A lower total in another row is a change of the measure, not a better detector.

* **The fixed schedule** (2,500 labels in every stream) still has much lower error than the frozen detector: 77.5% lower in CICIDS2017 (before 75.5%) and 74.4% in CSE (before 73.5%). The median over the eight datasets is 73.5% (before 73.0%). This is context without a test. The caveat of notebook 70 about the position of this schedule still applies.
* **A few warm-up labels matter.** In CICIDS2017 stream 2, 4 of 11,000 warm-up labels changed, and the frozen detector's error went from 10,890 (new scoring only) to 13,531. In CSE stream 2, 9 labels changed it from 13,447 to 16,752. In both, it found fewer rows of the first new attack family (568 to 303 of 990, and 657 to 325 of 999). One forest seed was used, so this shows that single-stream values are sensitive, not that one labelling gives better models.

## 5. What may and may not be said

* May: the choice of label for "Attempted" flows does not change the conclusion on H1, and in the two CIC datasets it changed the size of the differences but not their direction.
* May not: that the results are robust to labelling in general, that the two labellings are equivalent, or that T1 is better in CICIDS2017. That dataset has five streams from one source, and one of them gives nearly the whole difference.
* The new labels are the other extreme and not the truth. The marks come from the authors of the releases and were not checked here.
* Notebooks 46 to 49 and 70 were not repeated. Their CIC numbers use the original label. For the tests in notebooks 48, 49 and 70 the bounds in `DEVIATIONS.md` section 5 apply.
* Attack rates in CICIDS2017 stream 3 are 1.64% and 0.73% in windows 10-19 and 20-29, with 23 to 41 and 10 to 20 attacks per window. Recall there rests on 328 and 146 rows.

## 6. Files

`72_windows.csv` (counts of every window), `72_parts.csv`, `72_pairs.csv`, `72_datasets.csv`, `72_purchases.csv`, `72_alarms.csv`, `72_scoring_identity.csv`, `72_h1_descriptive.csv`, `72_reproduction.csv`, `72_must_stay.csv`, `72_meta.json`, `environment_72.txt`. The checkpoints hold labels and predictions of single rows and stay private.
