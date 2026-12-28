# Notebook 72: do the CIC results change if "Attempted" flows count as benign?

**Approved by Sandesh on 2026-12-28 with two corrections to the draft (commit c41d3d2). Both are made here and the design is frozen with this commit.** Nothing had been run on real data at that time. Later changes are dated revisions.

The two corrections: harm cannot be declared under the rule of notebook 45, whatever the two CIC results are (section 6); a lower error or smaller differences after the change are not certain, and the scoring step is checked with an exact identity (sections 4 and 5).
Sandesh's implementation notes were added in sections 3 and 5.

**Post hoc sensitivity analysis.** It was requested after every result of notebooks 45-71 and the counts of "Attempted" flows were known. Notebook 45 stays the primary analysis and notebook 71 stays closed. No earlier file is changed.

## 1. Question

The corrected CICIDS2017 and CSE-CIC-IDS2018 releases mark flows of an attack without malicious behaviour as "Attempted". We counted them as attacks. Their authors recommend benign when in doubt. How do the results of these two datasets change if the flows are benign in training and in evaluation?

## 2. Scope

| | Repeated in 72 | Not repeated |
|---|---|---|
| Streams | the 5 streams of CICIDS2017 and the 5 of CSE-CIC-IDS2018 | the other six datasets; streams with 2% or 10% attacks; control, gradual and recurring streams |
| Trigger | T1 | T0, T2, the six configurations of notebook 48 |
| Policies | **T1 triggered and budget-matched periodic** (the comparison); frozen and fixed periodic (4, 10, 16, 22, 28) for context | random time, replace memory, full label |
| Classifier | the random forest of notebook 45 | gradient boosting |

* **Only the two CIC datasets.** Among our datasets only these two releases carry the mark, and no concrete reason to run another dataset was found.
* **Why two more policies.** T1 bought nothing in CSE-CIC-IDS2018, so there triggered, matched and frozen are the same detector and their difference is 0. Without the fixed schedule, nothing would show how the label affects retraining in that dataset. Frozen needs no fit and the fixed schedule 50 per label convention, about a minute in total. They get no test.

## 3. What stays the same and what changes

**The same:** rows, their order and windows, the benign calibration pool, features, stream seeds (4500 + 10 i + s), 500 labels per purchase and at most 2,500, forest settings, error weights (10 per miss, 1 per false alarm), and the frozen code `runner.py`, `triggers.py`, `main45.py`. The mark is never a feature. Attacks are not topped up.

**Changed:** the label of every marked row becomes benign before any step that uses labels. That is one operation on the stream table. From the code, labels enter in four places:

| Place | Effect of the new label |
|---|---|
| Warm-up training rows | 7 rows in CICIDS2017 and 23 in CSE-CIC-IDS2018 become benign |
| Reference and calibration of T1 | the same rows leave the known-attack sample and join the benign reference |
| Purchased rows | marked rows are bought as benign |
| Evaluation | an alert on a marked row becomes a false alarm (cost 1); no alert is correct (before: a miss, cost 10) |

**Alarms are label-free only after the warm-up.** The threshold and the reference are built from warm-up labels, and one row more or fewer also changes the random calibration draws. So alarms can move for a technical reason:

* CICIDS2017 streams 0, 1, 3 and CSE-CIC-IDS2018 stream 1 have no marked warm-up row. Threshold, scores, alarms and purchases must be identical, and the notebook checks this. Only the counts of the classifier may use the borderline allowance of section 5.
* In the other six streams (CICIDS2017 2 and 4; CSE-CIC-IDS2018 0, 2, 3, 4) they can move. **Main version: recomputed from the start with the new labels**, as requested. The matched schedule is rebuilt from the new number of purchases, and each pair must have bought equally many labels.
* If the purchase windows of a stream change, both old schedules (triggered and matched) are also run with the new labels and the same purchased rows as before, which is verified. The gap to the main version is the joint effect of moved windows and any change in the number of purchases. This is reported beside the main version and never replaces it.

The setting "5% attacks" in the calibration windows is kept. It is a setting of T1 and still describes the quiet windows (4.9-5.0%).

## 4. Attack rate and how to read recall and error

Attack rate in percent after the change (before: 5% everywhere), from the published counts:

| Stream | Windows 0-9 | 10-19 | 20-29 | All |
|---|---|---|---|---|
| CICIDS2017 0 | 5.00 | 5.00 | 4.99 | 5.00 |
| CICIDS2017 1 | 5.00 | 5.00 | 5.00 | 5.00 |
| CICIDS2017 2 | 4.99 | 4.95 | **3.33** | 4.42 |
| CICIDS2017 3 | 5.00 | **1.64** | **0.73** | 2.46 |
| CICIDS2017 4 | 4.99 | 4.98 | 4.96 | 4.97 |
| CSE-CIC-IDS2018, five streams | 4.93-5.00 | 4.97-5.00 | 4.93-5.00 | 4.97-4.99 |

In stream 3 about 33 and then 15 attacks remain per 2,000 rows, instead of 100. A rate of 5% cannot be restored there, because only 736 botnet rows of the whole dataset are not marked. Reading rules, fixed now:

1. The notebook reports attack rows and attack rate for every window. Recall is given with its counts, for windows 0-9, 10-19, 20-29 and all, never as an average of window recalls. It is undefined if no attack is left. Recovery delay is not reported, because it needs recall per window.
2. With unchanged predictions, let M rows change from attack to benign and let A of them be predicted as attacks. Misses fall by M - A, false alarms rise by A, so the weighted error total (10 FN + FP) changes by **11 A - 10 M**. It falls if fewer than 10 in 11 of these rows are alerted and rises otherwise. After retraining with the new labels not even this holds, because the predictions change as well.
3. The difference between two policies changes by 11 times the difference in A, so it can grow, shrink or reverse. Example: in CICIDS2017 stream 3 matched periodic minus T1 is 840 in error units; if T1 alerted on 77 more marked rows than the periodic schedule, scoring alone would turn it into -7.
4. A change in error between the two label conventions is a change of the measure and not a better or worse detector. Policies are compared only within the same convention. FN, FP and the relative reduction are always shown beside the error.

## 5. Order of the run

1. **Checks.** Hashes of the data, stream files and frozen code; the counts of notebook 71 are reproduced exactly.
2. **Original labels first.** The four T1 policies in all 10 streams are compared with the saved records of notebook 45: purchase windows, labels, FN, FP, error, thresholds and scores. Each must be equal, or inside the borderline range used in notebooks 49 and 71. **Otherwise the notebook stops and no new-label result is produced.**
3. **New scoring only.** The saved predictions of step 2 are scored with the new labels. No training. In every window and for every policy the change must be exactly +A in FP, -(M - A) in FN and 11 A - 10 M in the total. Otherwise the notebook stops.
4. **New labels everywhere** (the main version). Step 2 to 3 is the effect of scoring; step 3 to 4 is the effect of training and, where they moved, of the purchase windows.
5. **Built-in control.** CICIDS2017 stream 1 has no marked row at all, so step 4 must repeat step 2, with the borderline range as the only allowance for the classifier.

## 6. What is reported

* Per stream, for every policy and for steps 2, 3 and 4: attack rate, recall, FN, FP, weighted error, purchase windows, labels bought, attack labels bought and marked rows among them.
* Per dataset: the mean difference matched periodic minus triggered (positive means the trigger was better), absolute and relative, and the sign in each of the five streams.
* **H1 with two revised and six unchanged datasets, descriptive only:** median difference, number of datasets on each side, relative reduction, the exact signed-rank p one-sided for a benefit of the trigger and two-sided, and the Hodges-Lehmann estimate with its interval (zeros included), all by the rules of notebook 45, sections 3 and 3a. All of them are given whatever the direction, marked "descriptive, post hoc". It is not added to any Holm family and never replaces the p of 0.719 of notebook 45.

**Known before the run.** With the other six datasets fixed:

* No result can support H1. For any two CIC values the one-sided p lies between 0.4453 and 0.9844. If CSE-CIC-IDS2018 stays at 0, it lies between 0.719 and 0.969. (0.4453 needs the two CIC differences to be equal; without ties the lowest is 0.4688.)
* The median relative reduction cannot rise above -0.25%, so the 10% benchmark is out of reach.
* **Harm cannot be declared.** The two-sided p can reach 0.046875, when both CIC differences lie below -0.0149. But PREREG_45 also asks for a Hodges-Lehmann interval entirely below 0. With eight datasets its upper end is the fourth largest average of pairs (each value also with itself). Four such averages from the six unchanged datasets are already 0 or more (0.0149, 0.0075, 0.0067, 0), and two new values cannot remove them. So the upper end is never below 0.
* This is a statement about the test over eight datasets. It does not rule out that T1 does clearly worse in one or both CIC datasets. That would be reported with its size.

So the notebook measures the size and direction of the two CIC results. It cannot rescue or replace the primary test. There is no pass mark and no "robust" verdict. If the sign of a dataset or stream changes, the text says so.

**Expected weak point.** In stream 3, T1 bought 52 attack labels and 46 were marked, so 6 remain; the matched schedule bought 57 and 37 remain. The purchase windows of this stream cannot change. So the new labels may well change T1's advantage there (+0.014), in either direction.

## 7. Limits

* Treating all marked flows as benign is the other extreme, not the truth. The mark comes from the release authors, and we have not checked it.
* Five streams of a dataset share their source and are not independent. Two datasets from one lab give no general statement.
* Notebooks 46-49 and 70 are not repeated. For the tests of notebooks 45, 48, 49 and 70 the bounds of `audit/71_attempted_bounds.py` remain, and the manuscript has to say that other CIC numbers use the original label.
* Paper 1 needs its own count and is not covered.

## 8. Practical

* New files only: `src/paper2/main72.py`, `tests/test_main72.py`, `notebooks/build_nb72.py`, results in `results/72/`. Tests use synthetic data, including: no marked row gives identical results; a marked row changes labels in all four places; unequal labels in a pair stop the run; the identity 11 A - 10 M; both CIC differences strongly negative (-0.03 and -0.04) give two-sided p 0.046875, upper limit 0 and no harm.
* Every stream is saved when finished; "Run all" continues from the last checkpoint.
* Estimated time: under 40 minutes on 8 cores for both label conventions (not measured; notebook 45 needed 20 minutes for these ten streams with all policies and three triggers).
* Published: code, tables and counts. Row numbers, labels of rows and checkpoints stay private.
* After the run: `results/72/RESULTS_72.md`, a dated entry in `DEVIATIONS.md`, and the limitation text of the manuscript replaced by the measured result.
