# Notebook 70: label budget, schedules, gradual and recurring drift, memory

**Draft for Sandesh's review, 2026-12-28. Not approved. Nothing has been built or run.** Notebook 49 is still under review. The design is frozen only by Sandesh's approval.

**Exploratory.** Designed after notebooks 45-49 were read. Notebook 45 stays the primary analysis and is not changed. These are the last planned experiments; notebook 71 is the final audit.

## 1. Questions

| Part | Question |
|---|---|
| 70A | How much does the error depend on *when* labels are bought, at an equal number of labels? Does T1 do better than a typical schedule, and not only better than one schedule? How does the error fall with the budget? |
| 70B | Does triggered retraining do better when the new families arrive gradually, or return? |
| 70C | Does keeping all purchased batches help, compared with keeping only the newest? |

**Common to all parts:** the 40 streams (8 datasets, 5 labs), 5% attacks, 30 windows of 2,000 rows, the random forest of notebook 45, 500 labels per purchase, at most 2,500, none after window 28, cumulative memory (except in 70C), prediction before purchase, the seeds of notebook 45.
Error = (10 FN + FP) / 60,000, averaged over the five streams of a dataset (n = 8). T1 is primary. All six configurations of notebook 48 are planned secondary, so none is chosen by its results.

## 2. Why the matched schedule needs a second comparator

The matched schedule is one evenly spaced schedule. Its position relative to the arrivals (windows 10 and 20) is an accident of the number of purchases. This can be seen from the design alone, before any result.
**Coverage** = the number of rows of a new family that come after a purchase whose window contained that family. The sudden streams have 2,000 such rows, and the largest possible coverage is 1,800.

| Purchases | Matched schedule | Its coverage | Mean coverage of all its shifted versions | Other positions with less / equal / more coverage |
|---|---|---|---|---|
| 1 | 14 | 500 | 310 | 19 / 1 / 8 |
| 2 | 9, 19 | **0** | 711 | **0 / 0 / 18** |
| 3 | 7, 14, 21 | 1,300 | 987 | 10 / 1 / 3 |
| 4 | 5, 11, 17, 23 | 1,400 | 1,209 | 6 / 2 / 2 |
| 5 | 4, 9, 14, 19, 24 | 1,000 | 1,444 | **0 / 0 / 8** |

So in coverage the schedule has the worst of all its positions for two and for five purchases, and is better than average for one, three and four. The fixed schedule (4, 10, 16, 22, 28) has a coverage of 1,600. Coverage is a property of the design; how much it matters for the error is what 70A measures.

## 3. 70A: schedules and budget

**Schedules, all fixed in `design/schedules_70.csv` before the run:**

* **Offsets.** The matched schedule for each number of purchases, moved as a whole to every feasible position: 29, 19, 15, 11 and 9 schedules for one to five purchases. For one purchase this is every useful window. The fixed schedule is also shifted to its 5 feasible positions.
* **Random.** 20 different schedules per stream for each of two to five purchases, drawn uniformly from windows 0 to 28, with a fixed seed per stream. For one purchase all 29 windows are already covered.
* **Zero purchases:** the frozen run.

**Main comparison.** For each trigger and stream, the mean error of all offset schedules *with the same number of purchases*, minus the saved error of the triggered run. Above 0, the trigger is better than a typical evenly spaced schedule with equal labels.

* T1: one-sided exact signed-rank test. Six configurations: the same, Holm over six. The two-sided p, the attainable floor, the 10% benchmark and the harm flag are reported as before.
* The same against the mean of the random schedules, without a test. For streams with one purchase the 29 single windows are used.
* The share of offset schedules that the trigger beats, per stream with purchases (a tie counts one half). Descriptive.

**Was the matched schedule unusual?** For each number of purchases and in all 40 streams: matched schedule minus the mean of its offsets, by dataset, and its rank among them. This answers the open question about (9, 19) without using the triggers. No test.

**Alignment.** Error reduction against frozen for each single purchase window (29 points per stream), and error against coverage and against the number of windows from each arrival to the next purchase, for all schedules. Descriptive, because schedules within a stream share data.

**Label budget.** Error at 0, 500, ..., 2,500 labels: mean over offsets and over random schedules, with the lowest and highest schedule. The lowest is chosen in hindsight and is not a policy. The triggers are shown at their actual spending. Notebook 46 changed the size of a purchase, which
is a different question.

## 4. 70B: gradual and recurring drift

**No new rows are needed.** Both patterns rearrange rows that the streams and their matched controls already have. Quiet windows, all benign rows and the positions of the attack rows stay as they are, so each pattern is paired with the sudden stream and with the control. No row occurs twice in a
stream. The same rows are used again across patterns, so the patterns are repeated measurements and not new evidence.

| Windows | Sudden (existing) | Gradual | Recurring |
|---|---|---|---|
| 0-9 | known | known | known |
| 10-14 | A | known to A: 10, 20, ..., 100 rows of A per window | A |
| 15-19 | A | (continued to window 19) | B |
| 20-24 | B | A to B: 10, 20, ..., 100 rows of B per window | A returns |
| 25-29 | B | (continued to window 29) | B returns |
| Rows used | A 1,000, B 1,000 | A 1,000, B 550, known 450 | A 1,000, B 1,000 |

* **Gradual:** the 450 known rows are the control's own rows for the same windows. A window therefore differs from its control only in the rows replaced by A or B. Exposure to B is smaller than in the sudden stream, and this is stated with every comparison.
* **Recurring:** the first and the second visit use different rows of the family.
* **Controls:** the matched controls of notebook 45, unchanged. Their alarms are saved, so they are not run again.
* **Detectors:** T1 and all six configurations with their saved thresholds, references, alarm rule and reference updates. Calibration uses warm-up rows only, so it is the same for every pattern. In the quiet windows all scores must equal the saved ones.

**Policies:** triggered, matched periodic, fixed periodic, frozen, and the mean of the offset schedules (as in 70A).

**Outcomes, separately for each pattern:**

* *Detection against controls:* both, real only, control only, neither. Gradual: windows 10-19 and 20-29, with the delay from the first mixed window (10, 20); the first fully switched windows are 19 and 29, so an alarm after the full switch is almost unobservable, and the table says so. Recurring: the four blocks of five windows, first visits
  and returns apart.
* *Retraining:* matched periodic minus triggered. T1: one-sided exact test, Holm over the two patterns. Six configurations: Holm over six within each pattern. Against the offset mean: no test.
* *Returns:* error in the first visit and in the return of each family, for frozen, triggered and fixed.
* *Between patterns:* only over the first five windows after each onset, which all patterns have, and descriptive.

## 5. 70C: memory

The fixed schedule (4, 10, 16, 22, 28) in both arms, with identical purchased rows. Arm 1 keeps all purchased batches, arm 2 only the newest. The warm-up stays in both. Both arms must be identical up to and including window 10, because they differ only after the second purchase.
Newest only minus all, two-sided exact signed-rank test (smallest possible p with 8 nonzero datasets: 0.0078). S4 of notebook 45 stays as reported.

**One point for Sandesh's decision.** In the original sudden streams family A never comes back after window 19. Forgetting A therefore costs nothing there, and the comparison mostly measures having fewer labels. The recurring streams of 70B are where forgetting can matter: A is bought in window 10, dropped at window 16, and returns at 20.
I recommend running the same two arms on the recurring streams as well, reported separately and without a second test. The arm that keeps everything is already part of 70B, so this adds one run per stream and no new data. Without it, 70C can say little about forgetting.

## 6. Checks before any result is shown

1. Stream, code, plan and package versions as in notebook 49; saved records of notebooks 45, 48 and 49 by hash; schedules equal to `design/schedules_70.csv`.
2. The random forest is replayed on frozen, matched and fixed schedules of the original streams and compared with the saved totals by the feasible-range check of notebook 49.
3. 70B: every pattern has the row counts of the table; no row twice in a stream; benign rows and attack positions unchanged; the pattern builder applied to "sudden" returns the original stream exactly; quiet-window scores equal the saved ones.
4. Equal labels within every comparison; no purchase after window 28.
5. One checkpoint per stream and part. After a stop the notebook continues from the last finished stream. The restart test on synthetic data is repeated before release.

## 7. Readings fixed in advance

| Outcome | Reading |
|---|---|
| 70A: T1 not better than the offset mean (p of 0.05 or more, no harm, below 10%) | No evidence that T1 times purchases better than a typical evenly spaced schedule. Not equivalence |
| 70A: T1 better than the offset mean, p below 0.05 | A timing advantage over a typical schedule, under the tested conditions. Notebook 45 stays primary, and a claim of benefit needs fresh data |
| Error of (9, 19) above the mean of its offsets in most datasets (5 or more of 8) | For two purchases the matched schedule was unfavourable. Comparisons that contain such streams, including the Kitsune result of notebook 48, partly reflect the comparator |
| Not so | No indication that (9, 19) was unfavourable in error, although its coverage is 0 |
| Large spread between schedules at an equal budget | Timing matters in this design, whether or not a drift alarm finds the good times |
| Error falls with the budget for every kind of schedule | Labels help. This says nothing about triggers |
| 70B: alarms in pattern and control alike | Little evidence that the alarms target gradual or returning families |
| 70B: advantage in one pattern only | Reported for that pattern. Not evidence that patterns differ |
| 70C: p below 0.05 | Retention changed the error under a forced schedule. Not a statement about triggered retraining |
| 70C: p of 0.05 or more | No evidence shown that retention matters in this setting |

A result significant in one part and not in another is not evidence of a difference between them. All leave-one-dataset-out and leave-one-lab-out medians are reported together.

## 8. Limits known in advance

* T1 bought labels in 12 of 40 sudden streams and in 7 of 8 datasets, so at most 7 datasets can be nonzero in 70A.
* Offsets and random schedules are not independent of each other. They describe variation within a stream and never add to n.
* The random forest only, so that budget, classifier and pattern are not multiplied. Notebook 49 covers the second classifier for sudden drift.

## 9. Time

70A needs about 13,000 random forest models, against 439 in notebook 49. My estimate is about 2 hours with 8 cores and 6 to 8 hours with 2, and less than an hour more for 70B and 70C with 8 cores. This is extrapolated from notebook 49 and not measured. The notebook prints its own estimate after the first stream, and it can be stopped and continued.
