# Notebook 49: does the retraining result depend on the classifier?

**Draft for Sandesh's review, 2026-12-28, second version (section 4, check 2: allowance for tied rows). Not approved. Nothing has been built or run on real data.** The design is frozen only by Sandesh's approval, and later changes are dated revisions.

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
2. **The random forest is replayed on every distinct schedule** with the code of notebook 49. Its false negative and false positive totals are compared with the saved ones, with one allowance fixed now.
   The forest adds the tree probabilities in parallel, in an order that can change between runs. A row whose attack probability is within 1e-9 of 0.5 can then change class through rounding alone. For each schedule, the false negatives may therefore
   differ by at most the number of attack rows this close to 0.5, and the false positives by at most the number of such benign rows. Without such rows the totals must be identical. Any larger difference stops the notebook.
   Every difference is listed with its number of tied rows, also when it is allowed. The random forest results shown in 49 are always the saved ones.
3. For each schedule the row numbers purchased by both classifiers are compared and must be identical.
4. Labels are equal between each triggered run and its matched schedule. Before the first purchase, every run equals the frozen run of the same classifier.
5. One checkpoint per stream. After a stop, the notebook continues from the last finished stream, and refuses checkpoints made with other code, another plan or another scikit-learn version. The restart test on synthetic data is repeated before release.

*Why not the fixed allowance of 30 rows from notebook 46.* Identical rows change class together: in a synthetic test (`design/ties_49.py`) one tied pattern had 40 copies in 60,000 rows. So 30 can be too small, and where no row is tied it would hide a real difference. In that
test 25 of 52 tied patterns changed class with the order of the trees, and no other row did. Purchases and training rows do not depend on predictions, so such a change stays in the window where it occurs. Gradient boosting adds its trees in a
fixed order and gave identical probabilities with one and four threads on synthetic data.

## 5. Outcomes

Error = (10 FN + FP) / 60,000 rows, averaged over the five streams of a dataset. The dataset is the unit (n = 8).

* **Primary, T1:** matched periodic minus triggered, one-sided exact signed-rank test as in notebook 45, with the two-sided p, the attainable floor, the number of zeros and the Hodges-Lehmann interval. The 10% practical benchmark is reported
  separately from significance.
* **Planned secondary:** the same for the six configurations, Holm over six. Only `p_holm` is interpreted.
* **Descriptive, always with labels beside the errors:** triggered against frozen and against the fixed schedule.
* **Side by side with the random forest:** relative reduction per dataset for both classifiers and their difference, without a test. Error of both frozen models. How many of the 80 events are degraded (recall below 0.8 in at least 5 of 10 windows) for each
  classifier and for both; 52 with the random forest.
* Balanced accuracy, recall, false alarms per 10,000 benign rows, misses per 1,000 attacks, error after window 10, fit time.

**Sensitivity, planned now because notebook 48 showed how fragile a median over eight datasets is:** every leave-one-dataset-out and leave-one-lab-out median, reported all together; and the result with the difference set to 0 in streams whose matched schedule is
(9, 19), one window before each arrival. This concerns 4 T1 streams, and 2 to 8 streams per configuration. Setting them to 0 is a check and not a correction; notebook 70 tests the schedules themselves.

## 6. Readings fixed in advance

| Outcome | Reading |
|---|---|
| T1: p of 0.05 or more, no harm, median reduction below 10% | No evidence of a timing advantage with this second classifier either. Not equivalence, and two classifiers are not all classifiers |
| T1: p below 0.05 | The result depends on the classifier. Both are reported, notebook 45 stays primary, and fresh data are needed for any claim of benefit |
| A configuration of notebook 48 passes Holm | The same, as a secondary finding |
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
