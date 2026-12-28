# Notebook 49: does the retraining result depend on the classifier?

**Approved by Sandesh on 2026-12-28 at commit a0c9ce8. The design is frozen.** This edit records the approval and changes only this paragraph. Nothing had been run on real data at that time. Later changes are dated revisions.

Changes requested by Sandesh after reading the second version (commit f28f10a), all made here: feasible ranges in the random forest check (section 4), the reading of a significant result (section 6) and the paired difference in absolute error (section 5),
and the attainable limits of the schedule sensitivity (section 5). Everything else was approved in principle and is unchanged.

**Exploratory.** Designed after notebooks 45-48 were read. Notebook 45 stays the primary analysis, with its random forest, and is not changed.

## 1. Question

Notebooks 45 and 48 retrained one classifier, a random forest. With a substantially different classifier, does retraining at the alarm times give lower error than the same number of purchases on a periodic schedule?

## 2. Scope

| | Repeated in 49 | Not repeated |
|---|---|---|
| Streams | all 40 (8 datasets, 5 labs), 5% attacks, sudden arrivals | the 2% and 10% streams, robustness datasets, matched control streams |
| Triggers | **T1 (primary)**; all six configurations of notebook 48 (planned secondary) | T0, T2 |
| Policies | triggered, budget-matched periodic, fixed periodic (4, 10, 16, 22, 28), frozen | random time, replace memory, full label |
| Labels | 500 per purchase, at most 2,500, none after window 28 | other budgets (notebook 70) |
| Classifiers | gradient boosting; the random forest only as a check | any third classifier or tuning |

All six configurations are included so that none is chosen by its results in notebook 48. No detector is run again: alarms depend on the traffic and not on the classifier, so the saved purchase windows of notebooks 45 and 48
are reused. The 40 streams contain 172 distinct schedules, each run once per classifier.

## 3. Classifier, fixed now

`HistGradientBoostingClassifier` of scikit-learn: `max_iter=100, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0, max_bins=255, early_stopping=False, random_state=42`, no class weights,
prediction by the larger class probability.

* These are the library defaults with one exception. By default early stopping switches on above 10,000 training rows. The warm-up has 11,000 rows, so it would hold out a random tenth of the labels. It is switched off.
* No setting is tuned, on any data, and none is changed after results are seen.
* Everything else equals the random forest runs: training rows, purchased rows, cumulative memory, warm-up medians for missing values (so that only the classifier differs), prediction before learning, no label delay.
* The classifier inside C2ST is also gradient boosting, with other settings and another task (reference or current window). It never sees attack labels, and its alarms are already fixed.

**Synthetic check** (`design/classifier_49.py`, 8 repetitions, no real data). A purchase holds about 25 attack rows, and gradient boosting needs 20 rows per leaf, so it might have been unable to learn a new family. Recall on the new family:

| Family shift | Purchases | Gradient boosting | Same, 5 rows per leaf | Random forest |
|---|---|---|---|---|
| 2.0 | 0 | 0.00 | 0.00 | 0.00 |
| 2.0 | 1 | 0.35 | 0.36 | 0.01 |
| 2.0 | 5 | 0.74 | 0.74 | 0.27 |
| 3.0 | 1 | 0.80 | 0.76 | 0.58 |
| 3.0 | 5 | 0.96 | 0.95 | 0.89 |

It can learn, and the leaf size makes little difference, so the default stays. The better recall of gradient boosting here holds for simple synthetic data only and is not a prediction for the real streams.

## 4. Checks before any result is shown

1. Stream hashes, code hash, plan hash and package versions are recorded; the purchase windows are read from the verified files of notebooks 45 and 48.
2. **The random forest is replayed on every distinct schedule** with the code of notebook 49, and its errors are compared with the saved ones.
   * *Why they can differ.* The forest adds the tree probabilities in parallel, in an order that can change between runs. A row whose attack probability is within 1e-9 of 0.5 (borderline) can then change class through rounding alone.
   * *Feasible range.* Smallest number of false negatives = attack rows predicted benign that are not borderline; largest = the same plus all borderline attack rows. For false positives the same with benign rows predicted as attacks. Every saved
     total has to lie within its range. Rows that are not borderline add nothing to the width, so without borderline rows the totals must be identical.
   * *Separately by part of the stream:* quiet windows (0-9), the two arrival windows (10 and 20) and the other drift windows. The saved records allow this for false negatives and false positives of every schedule. For the frozen run they
     allow it window by window.
   * A total outside its range stops the notebook. Every difference is listed with its range, also when it is allowed. The random forest results shown in 49 are always the saved ones.
   * This is a **consistency check**. The original predictions of single rows were not saved, and totals cannot show which predictions changed.
3. For each schedule the row numbers purchased by both classifiers are compared and must be identical.
4. Labels are equal between each triggered run and its matched schedule. Before the first purchase, every run equals the frozen run of the same classifier.
5. One checkpoint per stream. After a stop, the notebook continues from the last finished stream, and refuses checkpoints made with other code, another plan or another scikit-learn version. The restart test on synthetic data is repeated before release.

*Why not the fixed allowance of 30 rows from notebook 46.* Identical rows change class together: in a synthetic test (`design/ties_49.py`) one borderline pattern had 40 copies in 60,000 rows. So 30 can be too small, and where no row is borderline it would hide a real
difference. In that test 25 of 52 borderline patterns changed class with the order of the trees, and no other row did. Purchases and training rows do not depend on predictions, so such a change stays in the window where it occurs. Gradient boosting adds its trees in a
fixed order and gave identical probabilities with one and four threads on synthetic data.

## 5. Outcomes

Error = (10 FN + FP) / 60,000 rows, averaged over the five streams of a dataset. The dataset is the unit (n = 8).

* **Primary, T1:** matched periodic minus triggered, one-sided exact signed-rank test as in notebook 45, with the two-sided p, the attainable floor, the number of zeros and the Hodges-Lehmann interval. The 10% practical benchmark is reported
  separately from significance.
* **Planned secondary:** the same for the six configurations, Holm over six. Only `p_holm` is interpreted.
* **Descriptive, always with labels beside the errors:** triggered against frozen and against the fixed schedule.
* **Side by side with the random forest, descriptive:** the timing advantage (matched periodic minus triggered) of both classifiers per dataset, and their paired difference, gradient boosting minus random forest, **in absolute weighted error** and for the relative
  reduction. All eight values, median and range, for T1 and the six configurations. No test. The absolute scale matters because a relative reduction also changes with the error of the comparator.
* Error of both frozen models. How many of the 80 events are degraded (recall below 0.8 in at least 5 of 10 windows) for each classifier and for both; 52 with the random forest.
* Balanced accuracy, recall, false alarms per 10,000 benign rows, misses per 1,000 attacks, error after window 10, fit time.

**Sensitivity, planned now because notebook 48 showed how fragile a median over eight datasets is:** every leave-one-dataset-out and leave-one-lab-out median, reported all together.

**Schedule sensitivity, descriptive only.** The result is also shown with the difference set to 0 in streams whose matched schedule is (9, 19), one window before each arrival. All 40 streams and 8 datasets stay in the denominator. No p-value is reported for it, because
few datasets can then differ from zero. The saved schedules fix the largest possible number of nonzero datasets for any classifier:

| Trigger | Streams with (9, 19) | Nonzero datasets possible, as run | With (9, 19) set to 0 | Smallest p after that, one-sided / two-sided |
|---|---|---|---|---|
| T1 | 4 | 7 | 5 | 0.03125 / 0.0625 |
| KS, R0 | 4 | 7 | 5 | 0.03125 / 0.0625 |
| KS, R1 | 3 | 7 | 5 | 0.03125 / 0.0625 |
| MMD, R0 | 3 | 6 | 5 | 0.03125 / 0.0625 |
| MMD, R1 | 3 | 6 | 5 | 0.03125 / 0.0625 |
| C2ST, R0 | 2 | 4 | 4 | 0.0625 / 0.125 |
| C2ST, R1 | 8 | 7 | 6 | 0.015625 / 0.03125 |

A dataset counts as possible when the trigger and its matched schedule bought in different windows in at least one stream. For C2ST with R1 all 8 datasets have purchases, but in CSE-CIC-IDS2018 the only purchase is in window 14 and so is the matched one, so its difference is
always zero. The floors are before Holm; for the six configurations the first Holm step multiplies them by 6. Setting differences to zero does not estimate what other schedules would have given. Notebook 70 investigates that.

## 6. Readings fixed in advance

| Outcome | Reading |
|---|---|
| T1: p of 0.05 or more, no harm, median reduction below 10% | No evidence of a timing advantage with this second classifier either. Not equivalence, and two classifiers are not all classifiers |
| T1: p below 0.05 | A timing advantage was observed for gradient boosting under the tested conditions. Whether the timing advantage differs between classifiers remains unresolved without a direct paired comparison. The paired differences of section 5 are shown beside it, without a test. Notebook 45 stays primary, and a claim of benefit needs fresh data |
| Significant with one classifier and not with the other | Not evidence of a difference between the classifiers |
| A configuration of notebook 48 passes Holm | The same as for T1, as a secondary finding |
| Harm: two-sided p below 0.05 and the whole interval below 0 | Triggered retraining had higher error than its matched schedule with gradient boosting, under the tested conditions |
| Gradient boosting has lower error under every policy | A statement about the classifier and not about timing |
| Fewer events are degraded with gradient boosting | How much the new families hurt depends on the classifier |
| The fixed schedule lowers the error of gradient boosting in fewer than 5 of 8 datasets | This classifier gains too little from the labels for 49 to say much about timing |
| Lower error only with more labels | Trade-off, timing unresolved |

T1 bought labels in 12 of 40 streams, whichever classifier is used, and the other 28 differences are exactly zero. CSE-CIC-IDS2018 has no T1 purchase, so at most 7 datasets can be nonzero. Notebook 49 cannot repair this limit.

## 7. Time

About 440 gradient boosting models. One took 1.8 s on one core with synthetic data of similar size (13,500 rows, 80 features). Together with the random forest replay I expect well under an hour. The notebook will time a complete
stream first and print its own estimate.

## 8. What notebook 70 has to cover (Sandesh, 2026-12-28)

Recorded here so that it is not lost. PLAN_70 will fix the details, and nothing below is part of notebook 49.

1. **Starting offsets.** For each number of purchases, the matched schedule moved to every feasible position. With windows 0 to 28 that is 29 schedules for one purchase, 19 for two, 15 for three, 11 for four and 9 for five.
2. **Randomised schedules** with fixed seeds and equal label expenditure.
3. **Label budget against performance**, from 0 to 2,500 labels.
4. **Gradual and recurring drift.**
5. **Alignment between purchases and arrivals:** error against the number of windows from each arrival to the next purchase. It has to cover (9, 19), and also the fixed schedule, which buys in window 10 itself.

The forced-schedule memory comparison (70C) stays as agreed. The original frozen comparisons are not changed.
