# Notebook 70: label budget, schedules, gradual and recurring drift, memory

**Approved by Sandesh on 2026-12-28 at commit ed1e1a7 (revision 1). The design is frozen.** This edit records the approval and changes only this paragraph. Nothing had been built or run at that time. Later changes are dated revisions. Section 10 lists the changes since the draft (90fa4b2). Notebook 49 is closed.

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

In coverage, the matched schedule has the worst of all its positions for two and for five purchases, and is better than average for one, three and four.

**The two schedules with five purchases are at opposite ends** (found in Sandesh's review, confirmed here). Both buy 2,500 labels.

| Schedule | Coverage | Mean of its shifted versions | Position |
|---|---|---|---|
| Matched, five purchases (4, 9, 14, 19, 24) | 1,000 | 1,444 | **Worst of 9** |
| Fixed (4, 10, 16, 22, 28) | 1,600 | 1,280 | **Best of 5** |

The fixed schedule lowered the median error against frozen by about 73% (random forest) and 72% (gradient boosting) in notebooks 45 and 49. A part of that may come from its position: it buys in window 10, exactly when A arrives, and in window 22, two windows after B. Coverage is a property of the design. How much it matters
for the error is what 70A measures.

**Theoretical coverage and actual exposure are kept apart.** Coverage only asks whether a purchase window contained the family. A purchase takes 500 of 2,000 rows, so in a sudden window it brings about 25 of the 100 attack rows, and in the first gradual window about 2 or 3 of 10. For every purchase in 70A, 70B and 70C the notebook records:

* the benign, known-attack, family A and family B rows bought, and whether the arriving family is among them (A in windows 10-19 and B in 20-29; in the recurring stream the family of the block);
* for every later window, how many purchased rows of its family are in the training set (**actual exposure**).

These numbers follow from the seeds and the stored order of the windows, so `design/patterns_70.py` already predicts them without data, and the notebook must find the same numbers. Over all 70A schedules a purchase brings 10 to 41 attack rows (mean 25). In sudden and recurring streams the arriving family is
always among them. In gradual streams 9% of the purchases in window 10 and in window 20 bring none of its rows, although coverage counts them. This is reported beside the errors and explains nothing by itself.

## 3. 70A: schedules and budget

**Schedules, all fixed in `design/schedules_70.csv` before the run:**

* **Offsets.** The matched schedule for each number of purchases, moved as a whole to every feasible position: 29, 19, 15, 11 and 9 schedules for one to five purchases. For one purchase this is every useful window. The fixed schedule is also shifted to its 5 feasible positions.
* **Random.** 20 different schedules per stream for each of two to five purchases, drawn uniformly from windows 0 to 28, with a fixed seed per stream. For one purchase all 29 windows are already covered.
* **Zero purchases:** the frozen run.

**Main comparison.** For each trigger and stream, the mean error of all offset schedules *with the same number of purchases*, minus the saved error of the triggered run. Above 0, the trigger is better than a typical evenly spaced schedule with equal labels.

* T1: one-sided exact signed-rank test. Six configurations: the same, Holm over six. The two-sided p, the attainable floor, the 10% benchmark and the harm flag are reported as before.
* The same against the mean of the random schedules, without a test. For streams with one purchase the 29 single windows are used.
* The share of offset schedules that the trigger beats, per stream with purchases (a tie counts one half). Descriptive.

**Arithmetic, fixed.**

* *Stream:* the comparator is the arithmetic mean over all offset schedules with exactly the number of purchases that the trigger made in this stream (29, 19, 15, 11 or 9 schedules; the matched one is included). It is the exact fraction (sum of the integer error totals) / (number of schedules x 60,000).
* *No purchase:* the comparator is the frozen run, which is also the triggered run. The difference is exactly 0, and the stream stays in the mean of its dataset and in all counts.
* *Dataset:* the exact mean of the five stream differences. All sums stay fractions until the test (`signed_rank_exact` in `stats.py`), so equal differences stay tied and true zeros stay zero whatever the denominators are. Floats are used only for display.
* *Relative reduction and the 10% benchmark:* as in notebook 45 (`main45.practical`). Dataset difference divided by the dataset mean of the comparator's error; if that error is 0, the value is 0 when the difference is 0 and -100% otherwise. Then the median over the eight datasets. Ratios are never averaged over streams.
* *Random schedules:* 20 are a sample. Their sampling error is reported: per stream the standard deviation divided by the square root of 20, combined over the five streams of a dataset as the square root of the summed squares divided by 5. It is 0 for streams without a purchase and for one purchase, where all 29
  windows are used. A dataset difference smaller than two standard errors is marked "sign uncertain from the draw of schedules". The offset means are complete lists and have no such error. This error says nothing about other streams or datasets.

**Three named schedules, in all 40 streams:** (9, 19), (4, 9, 14, 19, 24) and the fixed (4, 10, 16, 22, 28). For each, by dataset:

* the weighted error, the mean over its offsets, and their difference;
* its rank among its offsets (1 = lowest error, ties share the average rank), for the dataset mean and as the median of the five stream ranks;
* the best and the worst offset with their errors, chosen in hindsight and marked so.

The same table is given for the matched schedules with one, three and four purchases. For the two schedules with 2,500 labels also: their direct difference, their place among the 20 random schedules with five purchases, and the error reduction against frozen of both, of their two offset means and of the random mean. The last comparison shows how
much of the 73% remains when the position is typical and not the best. No tests.

**Alignment.** Error reduction against frozen for each single purchase window (29 points per stream), and error against coverage, against actual exposure and against the number of windows from each arrival to the next purchase, for all schedules. Descriptive, because schedules within a stream share data.

**Label budget.** Error at 0, 500, ..., 2,500 labels: mean over offsets and over random schedules, with the lowest and highest schedule. The lowest is chosen in hindsight and is not a policy. The triggers are shown at their actual spending. Notebook 46 changed the size of a purchase, which
is a different question.

## 4. 70B: gradual and recurring drift

**No new rows are needed.** The exact table of sources is fixed in `design/patterns_70.csv`. Both patterns rearrange rows that the streams and their matched controls already have. Quiet windows, all benign rows and the positions of the attack rows stay as they are, so each pattern is paired with the sudden stream and with the control. No row occurs twice in a
stream. The same rows are used again across patterns, so the patterns are repeated measurements and not new evidence.

| Windows | Sudden (existing) | Gradual | Recurring |
|---|---|---|---|
| 0-9 | known | known | known |
| 10-14 | A | known to A: 10, 20, ..., 100 rows of A per window | A |
| 15-19 | A | (continued to window 19) | B |
| 20-24 | B | A to B: 10, 20, ..., 100 rows of B per window | A returns |
| 25-29 | B | (continued to window 29) | B returns |
| Rows used | A 1,000, B 1,000 | A 1,000, B 550, known 450 | A 1,000, B 1,000 |

**Row selection. The construction is deterministic and uses no random number.** Each window has 100 attack slots. Slot j is the j-th attack row of the window in the stored order of notebook 42, where the rows of a family were already drawn in random order. Slots keep their positions in the window. "Own" is the row the sudden stream has
in that slot, "control" is the known row that the matched control of notebook 45 has in the same slot of the same window.

| Pattern | Window | Slots | Row |
|---|---|---|---|
| Gradual | 10 + j (j = 0 to 9) | 0 to 10(j+1) - 1 | A: own |
| | | the rest | known: control, same window and slot |
| | 20 + j | 0 to 10(j+1) - 1 | B: own |
| | | the rest | A: own row of window 10 + j, same slot, which was not used there |
| Recurring, first visits | 10 to 14 | all | A: own |
| | 15 to 19 | all | B: own rows of windows 20 to 24 |
| Recurring, returns | 20 to 24 | all | A: own rows of windows 15 to 19 |
| | 25 to 29 | all | B: own |

* **Gradual:** every one of the 1,000 A rows is used exactly once, 550 B rows are used, and the 450 known rows are the control's own rows. In windows 10-19 a window therefore differs from its control only in the A rows. Known rows occur only until window 18. **The comparison with sudden drift does not isolate the speed
  of arrival,** because B has 550 rows and not 1,000 and 450 known rows are added. This limit is stated with every comparison.
* **Recurring:** the attack rows of windows 15-19 and 20-24 change places. First visit and return use different rows of the family.
* **Seeds:** the purchased positions are drawn as in notebook 45, seed 4500 + 10 x dataset number (0 to 7) + stream. The same schedule buys the same positions in every pattern, so the numbers of benign and attack rows are equal and only the families differ. The random forest keeps its seed 42.
* **Controls:** the matched controls of notebook 45, unchanged. Their alarms are saved, so they are not run again.
* **Detectors:** T1 and all six configurations with their saved thresholds, references, alarm rule and reference updates. Calibration uses warm-up rows only, so it is the same for every pattern. In the quiet windows all scores must equal the saved ones. C2ST with R0 has a threshold of exactly 1 in 11 of 40 streams and cannot alarm there in any pattern; these streams are counted separately.

**Alarms at the border of two events.** An alarm needs two windows in a row above the threshold and is dated to the second one.

* *Main rule, as in notebooks 45 and 48:* an alarm belongs to the event that contains the window in which it is given. Each alarm belongs to one event only.
* *Border alarms:* an alarm in the first window of an event (10 and 20; recurring also 15 and 25) also rests on the last window of the event before. These are counted in their own column.
* *Strict rule, as a sensitivity:* both windows must lie inside the event. A border alarm then belongs to no event. If a later alarm inside the event exists, that one counts.
* Both rules are applied in the same way to the pattern and to its control. The purchase itself is not affected: it always happens in the window of the alarm.
* After an alarm the reference becomes the window of that alarm. An alarm at a return is therefore a change against the current reference. It does not mean that the family was recognised.

**Policies:** triggered, matched periodic, fixed periodic, frozen, and the mean of the offset schedules (as in 70A).

**Outcomes, separately for each pattern:**

* *Detection against controls:* both, real only, control only, neither. Gradual: windows 10-19 and 20-29, with the delay from the first mixed window (10, 20); the first fully switched windows are 19 and 29, so an alarm after the full switch is almost unobservable, and the table says so. Recurring: the four blocks of five windows, first visits
  and returns apart.
* *Retraining:* matched periodic minus triggered, with the arithmetic of 70A. T1: one-sided exact test, Holm over the two patterns. Six configurations: Holm over six within each pattern. Against the offset mean of the same number of purchases: no test.
* *Returns:* error in the first visit and in the return of each family, for frozen, triggered and fixed.
* *Between patterns:* only over the first five windows after each onset, which all patterns have, and descriptive.

## 5. 70C: memory

The fixed schedule (4, 10, 16, 22, 28) in both arms, with identical purchased rows. Arm 1 keeps all purchased batches, arm 2 only the newest. The warm-up stays in both. Both arms must be identical up to and including window 10, because they differ only after the second purchase.
Newest only minus all, two-sided exact signed-rank test (smallest possible p with 8 nonzero datasets: 0.0078). S4 of notebook 45 stays as reported.

**Returning attacks (included, decided by Sandesh).** In the sudden streams family A never comes back after window 19, so forgetting it costs nothing there. The same two arms are therefore also run on the recurring streams. A is bought in window 10, dropped by the second arm in window 16, and returns in 20; B is bought in 16, dropped in 22, and returns in 25.

A purchase helps only from the next window on, so there are two periods in which only retained labels can help:

| Return | Windows before new labels can help | Purchases kept, all / newest only | Rows in training, all / newest only |
|---|---|---|---|
| A | 20 to 22 | 4, 10, 16 / 16 | 12,500 / 11,500 |
| B | 25 to 28 | 4, 10, 16, 22 / 22 | 13,000 / 11,500 |

* For each period and both arms: recall and weighted error by dataset (pooled over the five streams), the paired difference, the median and range over datasets, and the number of purchased rows of the returning family in training. Frozen is shown as a reference.
* The whole stream and the windows after the new purchase (23-24, 29) are reported beside it.
* Descriptive, without a second test.

**Limit.** The arm that keeps everything also trains on more rows (table above). The comparison measures the operational effect of keeping labels. It cannot completely separate forgetting from the size of the training set.

## 6. Checks before any result is shown

1. Stream, code, plan and package versions as in notebook 49; saved records of notebooks 45, 48 and 49 by hash; schedules equal to `design/schedules_70.csv`.
2. The random forest is replayed on frozen, matched and fixed schedules of the original streams and compared with the saved totals by the feasible-range check of notebook 49.
3. 70B: every pattern equals `design/patterns_70.csv` by row number and has the row counts of the table; no row twice in a stream; benign rows and attack positions unchanged; the pattern builder applied to "sudden" returns the original stream exactly; quiet-window scores equal the saved ones.
4. The purchased rows by family equal the prediction of `design/patterns_70.py` for every purchase. Equal labels within every comparison; no purchase after window 28.
5. One checkpoint per stream and part. After a stop the notebook continues from the last finished stream. The restart test on synthetic data is repeated before release.

## 7. Readings fixed in advance

| Outcome | Reading |
|---|---|
| 70A: T1 not better than the offset mean (p of 0.05 or more, no harm, below 10%) | No evidence that T1 times purchases better than a typical evenly spaced schedule. Not equivalence |
| 70A: T1 better than the offset mean, p below 0.05 | A timing advantage over a typical schedule, under the tested conditions. Notebook 45 stays primary, and a claim of benefit needs fresh data |
| Error of (9, 19) above the mean of its offsets in most datasets (5 or more of 8) | For two purchases the matched schedule was unfavourable. Comparisons that contain such streams, including the Kitsune result of notebook 48, partly reflect the comparator |
| Not so | No indication that (9, 19) was unfavourable in error, although its coverage is 0 |
| The fixed schedule has lower error than the mean of its offsets in 5 or more of 8 datasets | Part of its reported advantage goes with a favourable position. The reduction of the offset mean is then quoted beside the 73% wherever the fixed schedule is discussed |
| The same for (4, 9, 14, 19, 24), but higher error | Comparisons with five purchases partly reflect an unfavourable comparator |
| A purchase with high coverage and little error reduction | Its actual exposure is shown beside it. A cause is not claimed |
| Large spread between schedules at an equal budget | Timing matters in this design, whether or not a drift alarm finds the good times |
| Error falls with the budget for every kind of schedule | Labels help. This says nothing about triggers |
| 70B: alarms in pattern and control alike | Little evidence that the alarms target gradual or returning families |
| 70B: main and strict alarm rule disagree | Both are reported, and the reading follows the more cautious one |
| 70B: advantage in one pattern only | Reported for that pattern. Not evidence that patterns differ |
| 70C, returns: the arm that keeps everything has higher recall in 20-22 and 25-28 in most datasets | Keeping labels helped before new labels arrived, in this design. Not a pure effect of forgetting, because the training sets differ in size |
| 70C: p below 0.05 | Retention changed the error under a forced schedule. Not a statement about triggered retraining |
| 70C: p of 0.05 or more | No evidence shown that retention matters in this setting |

A result significant in one part and not in another is not evidence of a difference between them. All leave-one-dataset-out and leave-one-lab-out medians are reported together. All sensitivity analyses are descriptive and carry no test.

## 8. Limits known in advance

* T1 bought labels in 12 of 40 sudden streams and in 7 of 8 datasets, so at most 7 datasets can be nonzero in 70A.
* Offsets and random schedules are not independent of each other. They describe variation within a stream and never add to n.
* The random schedules sample when labels are bought. Which rows are bought in a window is drawn with one seed per stream, so this source of variation is not studied.
* The gradual pattern changes speed and exposure together, and the memory comparison changes forgetting and training size together.
* The random forest only, so that budget, classifier and pattern are not multiplied. Notebook 49 covers the second classifier for sudden drift.

## 9. Time

70A needs about 13,000 random forest models, against 439 in notebook 49. 70B needs at most about 12,000, depending on how many purchases the detectors make, and its detector scores took 19 minutes for the original streams and controls in notebook 48. My estimate is 2 to 4 hours with 8 cores and about four times as
long with 2. This is extrapolated from notebooks 48 and 49 and not measured. The notebook prints its own estimate after the first stream, and it can be stopped and continued.

## 10. Changes after the review of the draft

| Sandesh's point | Where |
|---|---|
| 1. Both schedules with five purchases, and (9, 19), reported explicitly | Sections 2, 3 and 7 |
| 2. Purchased rows by family for every purchase, apart from coverage | Sections 2, 3 and 6 |
| 3. Row selection, seeds and border alarms fixed | Section 4, `design/patterns_70.py`, `design/patterns_70.csv` |
| 4. Memory comparison on returning attacks, windows 20-22 and 25-28, training size stated | Sections 5, 7 and 8 |
| 5. Arithmetic of the offset means, streams without purchases, relative reduction, sampling error of the random schedules | Section 3 |

The parts keep the names of the draft: 70A schedules and label budget, 70B gradual and recurring drift, 70C memory. Triggers, datasets, classifier, schedules and tests are unchanged, and `design/schedules_70.csv` is the file that was reviewed.
