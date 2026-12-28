# Plan 71: final statistical and reproducibility audit

**Status: FROZEN on 2026-12-28. Nothing has been run on real data before this commit.** Sandesh reviewed revision 1 (commit bdbc30e) at 15:01 UTC, approved the complete scope, asked for three technical clarifications, and asked that the plan be frozen after them ("After these corrections, freeze it and finish the paper"). This version contains the three clarifications and no other change of content. Section 10 lists the changes of both reviews.

**What 71 is.** A check of notebooks 42 to 49 and 70. It adds no dataset, detector, classifier, schedule, hypothesis or test. It can confirm a reported number, correct it, or mark it as not checkable. It cannot produce a new finding. Notebook 45 stays the primary analysis. After 71 the scope closes.

## 1. What is already checked, and what is not

| Notebook | Independent recheck in `audit/` | Open points |
|---|---|---|
| 42 | none | Its result tables and stream indices are only on Drive. The manuscript uses two of the tables |
| 43, 44 | none | Pilot and diagnostics. No claim of benefit rests on them |
| **45** | **no script** | H1 and the event counts were recomputed once and recorded in `RESULTS_45.md`. S1-S5, T0, sensitivity and diagnostics have no committed recheck. Counts per window were not saved, only totals. Package versions were not recorded |
| 46 | `46_recheck.py` | Package versions were not recorded. The saved tables hold no purchase windows; those are in the checkpoints on Drive |
| 47 | `47_recheck.py`, 19 checks from the repository alone, 20 with the checkpoints | The checkpoints are only on Drive |
| 48 | `48_recheck.py`, 19 checks | Needs the 40 checkpoints, which are only on Drive |
| 49 | `49_recheck.py`, 21 checks | none |
| 70 | `70_recheck.py`, 27 checks | none |

**The largest gap is the primary notebook.** Later notebooks reproduced a part of 45 exactly: the frozen, T1 triggered, matched and fixed runs (49, and in part 70), and the T1 scores (47). The runs behind S1 (full labels), S3 (random time), S4 (replace memory), S5 (T2) and T0 were never repeated.

`PREREG_45.md` says in its section 8 "Deviations: none yet" and calls the final audit notebook 47. The file is frozen and is not edited. Part D collects what changed in a separate file.

## 2. Part A: recomputation from saved files

One command, `python audit/71_audit.py`, runs the existing rechecks and the new checks and writes one line per check: **pass, fail, or unavailable** with the missing file. An unavailable check is never counted as passed. The new code imports nothing from `src/`.

1. **Notebook 45 (new script, `audit/45_recheck.py`).** First every dataset difference as an exact fraction from the integer error totals per stream and policy, then the tests: H1, S1-S5, T0, the sensitivity rows, Holm, all leave-out medians, the Hodges-Lehmann intervals, r_i, the 10% benchmark and the harm rule. S1 keeps its shifted margin of 0.01 and its effect on the unshifted scale; balanced accuracy is recomputed from the recovered counts. From the event rows: detection, controls, delays and quiet fires.
2. **Reasons for a zero.** Every zero stream difference in a comparison of two policies gets the first reason that applies, and every zero dataset difference gets reason 4 or the reasons of its streams:

   | Code | Reason | How it is decided |
   |---|---|---|
   | 1 | No labels bought | Neither run bought labels, so both are the frozen model |
   | 2 | Identical runs | Same purchase windows, same rows and same memory, so both models saw the same data |
   | 3 | Different training data, equal error | The purchases or the memory differ, and the integer totals are equal |
   | 4 | Cancellation | The dataset difference is 0, and at least two stream differences are not |

   For S4 both arms have the same purchases. A stream with fewer than two purchases is reason 1 or 2, because the memories are then equal. For each test the table shows how many streams could differ at all, beside n and m. A zero never comes from rounding.
3. **Attainable p-values.** n, m, zeros, missing and the smallest possible p for every test, each with its own denominator. Each p must be a value that its m and its ties allow.
4. **Multiplicity ledger (`71_tests.csv`).** Every p-value in 45 to 49 and 70 with its family, its place in Holm, its raw and adjusted value, and its status: primary, secondary, robustness, exploratory, descriptive or supplementary. The families stay as they were frozen. **No new correction is applied across notebooks.** Adjustments that were not planned, such as the two-sided Holm value of 0.1875 for the harm flag of MMD with R1 in 70B, are marked as supplementary and kept apart from the planned one-sided tests.
5. **Labels and purchase deadline.** Purchases, labels and unused budget for every run. Equal labels inside every comparison that is called matched. No more than 2,500 labels, except the full-label policy of S1.
   * **Rule for every run: purchase window + label delay is at most 28.** Without a delay the last purchase is in window 28, with a delay of 1 in window 27, and with a delay of 3 in window 25.
   * Notebook 46 already used this rule (`last_purchase_window` in `src/paper2/runner.py`, and `PLAN_46.md`). The audit confirms it from the saved runs of R3 and R4 in two independent ways. *Triggered runs:* the checkpoints store the purchase windows (`trig['purchases']`) and, separately, the windows of the retraining. The two must satisfy **retraining window = purchase window + label delay** for every purchase. *Periodic runs:* the purchase windows are built again from the frozen schedule formula and the number of purchases, and must satisfy the same equation against the recorded retraining windows.
6. **Agreement between notebooks.** Two values must be equal only when the rows, classifier, preprocessing, policy, detector, reference and drift pattern are the same. The table of comparisons is written before the check runs. Planned differences are listed as such and not compared: gradient boosting in 49, the other references in 48, the altered patterns in 70B, the memory arms in 70C.
7. **Units.** Every test uses at most 8 dataset values. Streams, schedules, patterns and classifiers are never counted as datasets. The lab-level rows of 45 stay direction checks.
8. **Rounded numbers** in reports and in the manuscript are compared at the precision that is printed.

## 3. Part B: checks that need the datasets (Colab)

Run by Sandesh in one notebook, `71_final_audit.ipynb`, with a checkpoint per stream.

1. **Files.** SHA-256 of the cleaned data against `45_meta.json`, and of the stream files against `42_meta.json`.
2. **Rows, by identity.** No row number is used twice within a stream or in two streams of a dataset. Sharing that is intended is listed and not counted as a fault: the benign calibration pool of a dataset, the paired controls, and the patterns of 70B.
3. **Rows, by content.** Equal feature vectors under different row numbers are a separate table. It includes the share of evaluation rows whose vector is in the warm-up, against `42_stream_overlap.csv`. These overlaps are known and are reported, not repaired.
4. **Missing values.** `warmup_medians` fills a missing cell with the median of the warm-up. It uses 0 for a feature that is missing in *every* warm-up row. That is the frozen rule, so such a 0 is not a fault, but it must be visible. For every dataset and stream the notebook records:
   * the number of missing cells, by feature and by segment;
   * the features whose warm-up median is 0 although values exist;
   * the features that are missing in every warm-up row;
   * every cell that was filled with 0, with which of the two reasons.

   The counts are reported even when they are zero. The check fails only if a cell was filled with anything else than this rule gives.
5. **No use of future data.** On two real streams, one with several T1 purchases and one without, all rows after a window t are replaced by other rows. Scores, alarms, purchases and errors up to t must stay identical, for t = 9, 14 and 24. **Two comparators are retrospective by design and are left out: the matched periodic schedule, and the random-time schedule of S3.** Both take their number of purchases from the whole run of the trigger, so changed future rows may rightly change their earlier purchases. This also holds for the matched schedules of T2 and T0. The audit confirms that the paper says so for both.
6. **Full repeat of notebook 45 (decided by Sandesh).**
   * *What runs:* all 40 streams, all 11 policy runs per stream (T1 with its seven policies, T2 and T0 with triggered and matched) and the matched controls, with the original seeds and the frozen code of commit bd38e6d. The four files that decide the result (`runner.py`, `triggers.py`, `stats.py`, `main45.py`) are unchanged since then, and the notebook checks their hashes.
   * *Where:* `results/71/repeat45/`. The files of notebook 45 are only read.
   * *What is saved in addition:* FN, FP, TP and TN for every window, purchase windows, thresholds, scores, package versions and the hashes of all inputs. The frozen code returns only totals, so the notebook keeps a copy of the counts as they pass through. No frozen file is edited.
   * *Comparison:* every total, alarm, purchase and threshold. The result is one of three and is stated per run: **exactly equal; not equal but inside the range that borderline rows of the forest allow** (the rule of notebook 49); **outside the range**. The predictions of single rows were not saved in notebook 45, so the number of changed predictions cannot be recovered from the totals and is not claimed. Reported instead, for every run: FN and FP of the original and of the repeat, their absolute differences, the number of borderline rows, the feasible ranges, and whether a statistical conclusion changed.
   * *Inference:* H1 and S1-S5 are computed from the repeat only to compare them with the original. If any p-value, Holm decision, harm flag or 10% benchmark leads to another conclusion, the stop rule of section 6 applies, **even when every count is inside its range**.
   * This is a reproduction with the same data, streams and seeds. It is not new evidence. The original results stay the primary analysis and are never replaced. The versions of the original run stay unknown, and the repeat documents only its own.

## 4. Part C: the manuscript and the supplement

This part starts when the text is complete, and it covers both files after the split and renumbering. Its files stay out of the public repository.

1. **Claims table.** One line per number or claim in the abstract, text, tables, captions and figures: the sentence, the source file and cell, the recomputed value, and a verdict (correct, wrong, not supported, wording).
2. **Tables and figures.** Built again from the saved files and compared with the ones in the manuscript.
3. **Wording.** "No evidence" is never turned into "no effect" or "equal". Labels stand beside every gain. The 59% stands beside the 73%, and both are limited to the random forest and the sudden streams. Ranks of schedules are given with their counts (7 of 8 datasets). The way a ratio was aggregated is stated. The matched schedule is called retrospective. Exploratory parts are called exploratory, and 46 to 49 and 70 are never called independent confirmation. All leave-out medians are given together where one is given.
4. **Review of 28 December.** Every correction in Sandesh's review is checked off by page.
5. **Appendix.** Source, version, licence and rows of every dataset, checked against the provider's page. If a licence cannot be confirmed, the appendix says so.
6. **Statements.** The data, code and AI-use statements are compared with what is really released and with the policy of the target journal.

## 5. Part D: reproducibility index and archive

1. **Provenance table.** Five roles are recorded separately for every notebook: approved text, approval recorded, code that ran, notebook released, results. **Two roles may share a commit, and no order is inferred from a hash.** Already read from the repository:

   | Notebook | Approved text | Approval recorded | Code that ran | Notebook released | Results |
   |---|---|---|---|---|---|
   | 45 | d4d05f2 | d4d05f2 | bd38e6d | 80e0fd2 | cbb3306 |
   | 48 | 4a35298 | 0f79d1e | 0f79d1e | f05ea99 | 9e4f4c9 |
   | 49 | a0c9ce8 | 358a0f5 | 358a0f5 | 97e8b75 | b098b4a |
   | 70 | ed1e1a7 | f852add | f852add | d9adae7 | 7f3c363 |

   Checks: (a) the difference between the approved text and the text at the approval commit is shown in full and contains only the approval and notes that Sandesh agreed to; (b) the hash that the run saved equals the plan file at the commit that the run used. For 48, 49 and 70 the saved hash belongs to the approval commit and not to the approved text (70: 468d13ae at f852add, 4eea755e at ed1e1a7), so the rule of the draft would have failed without any fault; (c) times are taken from the recorded run times and commit dates, and are called what they are.
2. `REPRODUCE.md`: for every notebook the inputs with hashes, outputs, recheck command, the files that the recheck needs, run time and status. A second table shows which notebook numbers belong to which paper (Paper 1: 29-34 and 50-69; Paper 2: 35-49, 70 and 71), with links to both repositories.
3. `DEVIATIONS.md`: every change against a frozen plan or pre-registration, with date, reason, and whether results had been read. It includes the renumbering, addendum 1, the median delay supplement of 45, the additions made after reading in 46, 47 and 48, and the corrections of `RESULTS_70.md`.
4. **Archive, for release if permitted:** source code and frozen plans; instructions to obtain and preprocess every dataset; results as CSV or Parquet, including counts per window and schedules; verification scripts; `requirements.txt` and the environment of 48, 49, 70 and 71; the deviation and test ledgers; a manifest with every file, its hash and its access status.
5. **Stream indices, labels and checkpoints (decided by Sandesh).** All are kept, with their hashes in the manifest. **The original binary checkpoints stay private.** Indices and labels are reviewed file by file for each dataset, for rights and for content. Where permission is unclear, the file is withheld and the instructions show how to build it again from the provider's data. A hash is never presented as a substitute for the data. Sandesh decides on the release after this review.
6. **Files missing in the repository.** The small tables of notebook 42, `45_meta.json` and the two row-level event tables of 45 are added after the same review.
7. `README.md` brought up to date: contents, paths and notebook list.
8. **Clean start.** A fresh copy of the repository on another machine runs part A twice: with the repository only, where it must list the unavailable checks, and with the documented extra inputs, where none may be unavailable.

## 6. Rules fixed in advance

| Finding | What happens |
|---|---|
| Counts, purchases, alarms from saved files | Must be equal exactly |
| p-values and exact fractions | Equal exactly. Other decimals within 1e-9, printed numbers at their printed precision |
| A number in a report or in the manuscript is wrong, and the reading stays the same | Corrected with a dated note that shows the old and the new value |
| A result of H1 or S1-S5 changes, or any reading changes | **The audit stops and Sandesh is told first.** Nothing is corrected before Sandesh has decided |
| The repeat of 45 is outside the borderline range, or its inference differs | Same as above. The original result stays the reported one until the cause is known, and both are disclosed |
| The repeat is inside the range but not equal, with the same inference | Reported as such, with the FN and FP totals of both runs, their absolute differences, the number of borderline rows, the feasible ranges and the unchanged conclusions. No number of changed predictions is claimed. Not called an exact reproduction |
| Something cannot be checked | "Unavailable", with the reason. Never counted as passed |
| A check fails because the audit code is wrong | Fixed, and the failure is listed in the report |

Frozen files (`PREREG_45.md` and the approved plans) are never edited. No result file of an earlier notebook is overwritten. The audit code is tested on altered copies before release, and it must catch every alteration.

## 7. Limits

* The audit is done with the help of the same tools that wrote much of the code. The recheck code is separate, but it is not an outside review. Sandesh recommends an independent human review before submission.
* The cleaning of the raw datasets (notebooks 36 to 41) is checked by file hash from the cleaned files on. It is not run again.
* A successful repeat shows that the results can be reproduced with the same data. It says nothing about other data.
* The small number of active T1 streams (12 of 40) and the limited power stay as they are.

## 8. Order and time

1. The plan is frozen with this commit.
2. The code of parts A and B is released after tests on synthetic streams, a stop-and-resume test and the test with altered copies.
3. Sandesh runs the notebook. The first run of 45 took about 70 minutes, so the repeat should take about as long on a similar machine. The other checks of part B are not measured yet. The notebook continues from the last finished stream after a stop.
4. Part D, then part C when the manuscript text is complete. The report is `results/71/RESULTS_71.md`.
5. Sandesh closes 71, and the scope closes.

## 9. Decisions of Sandesh (2026-12-28)

| Question | Decision |
|---|---|
| Repeat the complete notebook 45, with frozen code, seeds and every policy | Yes, in a separate folder |
| Keep stream indices and checkpoints | Yes |
| Release them publicly | Only after the licence and content review; binary checkpoints stay private |
| New experiments | No |

## 10. Changes after the review of the draft

| Point | Where |
|---|---|
| A. Commit roles recorded separately, hash of the file that the run used | Section 5, point 1 |
| B. Missing values: zero medians, features without any warm-up value, every filling with 0 | Section 3, point 4 |
| C. Purchase window + label delay at most 28 | Section 2, point 5. Notebook 46 already followed this rule |
| D. Four reasons for a zero | Section 2, point 2 |
| E. Contents of the archive, file-by-file review, private checkpoints | Section 5, points 4 to 6 |
| Repeat: counts per window, three outcomes, stop rule on the inference | Section 3, point 6, and section 6 |
| Equality only under equal conditions, row identity apart from equal vectors | Section 2, point 6, and section 3, points 2 and 3 |
| Differences before p-values, S1 margin, own denominators, printed precision | Section 2, points 1, 3 and 8 |
| Unavailable checks, clean start with and without extra inputs | Section 2, and section 5, point 8 |
| **Second review (revision 1).** Random-time comparator is retrospective too and is left out of the future-data test | Section 3, point 5 |
| **Second review.** No claim about the number of changed predictions; totals, differences, borderline rows and ranges instead | Section 3, point 6, and section 6 |
| **Second review.** Notebook 46: saved purchase windows against retraining windows, periodic schedule built again | Section 2, point 5 |
