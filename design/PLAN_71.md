# Plan 71: final statistical and reproducibility audit

**Status: DRAFT for Sandesh's review, 2026-12-28. Not frozen. Nothing in this plan has been built or run.** Notebook 70 is still under review. If that review changes a result, this plan is updated first.

**What 71 is.** A check of notebooks 42 to 49 and 70. It adds no dataset, detector, classifier, schedule, hypothesis or test. It can confirm a reported number, correct it, or mark it as not checkable. It cannot produce a new finding. Notebook 45 stays the primary analysis. After 71 the scope closes.

## 1. What is already checked, and what is not

| Notebook | Independent recheck in `audit/` | Open points found while writing this plan |
|---|---|---|
| 42 | none | Its result tables and stream indices are only on Drive. The manuscript uses two of the tables |
| 43, 44 | none | Pilot and diagnostics. No claim of benefit rests on them |
| **45** | **no script** | H1 and the event counts were recomputed by hand and recorded in `RESULTS_45.md`. S1-S5, T0, sensitivity and diagnostics have no committed recheck. Counts per window were not saved, only totals. Package versions were not recorded |
| 46 | `46_recheck.py` | Package versions were not recorded |
| 47 | `47_recheck.py`, 19 checks from the repository alone, 20 with the checkpoints | The checkpoints are only on Drive |
| 48 | `48_recheck.py`, 19 checks | Needs the 40 checkpoints, which are only on Drive |
| 49 | `49_recheck.py`, 21 checks | none |
| 70 | `70_recheck.py`, 27 checks | none |

**The largest gap is the primary notebook.** Later notebooks reproduced a part of 45 exactly: the frozen, T1 triggered, matched and fixed runs (49, and in part 70), and the T1 scores (47). The runs behind S1 (full labels), S3 (random time), S4 (replace memory), S5 (T2) and T0 were never repeated.

`PREREG_45.md` says in its section 8 "Deviations: none yet" and calls the final audit notebook 47. The file is frozen and is not edited. Part D collects what changed in a separate file.

## 2. Part A: recomputation from saved files

One command, `python audit/71_audit.py`, runs the existing rechecks and the new checks and writes one table with a line per check. The new code imports nothing from `src/`.

1. **Notebook 45 (new script, `audit/45_recheck.py`).** From the integer error totals per stream and policy: H1, S1-S5, T0, the sensitivity rows, Holm, all leave-out medians, the Hodges-Lehmann intervals, r_i, the 10% benchmark and the harm rule. From the event rows: detection, controls, delays and quiet fires. S1 uses balanced accuracy, which is recomputed from the recovered counts.
2. **Zeros.** For every signed-rank test: which datasets are exactly 0, and whether it is because nothing was bought or because the totals are equal. No value is 0 through rounding.
3. **Attainable p-values.** n, m, zeros, missing and the smallest possible p for every test. Each p must be one of the values that its m and its ties allow.
4. **Multiplicity ledger (`71_tests.csv`).** Every p-value in 45 to 49 and 70 with its family, its place in Holm, its raw and adjusted value, and its status: primary, secondary, robustness, exploratory or descriptive. The families stay as they were frozen. **No new correction is applied across notebooks.** The number of tests is reported beside the ledger, so that a reader can judge it.
5. **Labels.** Purchases, labels and unused budget for every run. Equal labels inside every comparison that is called matched. No purchase after window 28 and no more than 2,500 labels, except the full-label policy of S1.
6. **Agreement between notebooks.** The same quantity must have the same value everywhere: frozen, T1, matched and fixed errors in 45, 48, 49 and 70, and alarms in 45, 47, 48 and 70.
7. **Units.** Every test uses at most 8 dataset values. Streams, schedules, patterns and classifiers are never counted as datasets. The lab-level rows of 45 stay direction checks.

## 3. Part B: checks that need the datasets (Colab)

Run by Sandesh in one notebook, `71_final_audit.ipynb`, with a checkpoint per stream.

1. **Files.** SHA-256 of the cleaned data against `45_meta.json`, and of the stream files against `42_meta.json`.
2. **Rows.** No row twice within a stream or between the streams of a dataset. Control rows unused elsewhere. Share of evaluation rows whose exact vector is in the warm-up, against `42_stream_overlap.csv`. These overlaps are known and are reported, not repaired.
3. **Missing values.** Number of missing cells per dataset, and that each was filled with the median of the warm-up and never with 0 (unless the median is 0).
4. **No use of future data.** On two real streams, one with several T1 purchases and one without, all rows after a window t are replaced by other rows. Scores, alarms, purchases and errors up to t must stay identical, for t = 9, 14 and 24. The offset and matched schedules are excluded from the claim: the matched one is retrospective by design, and the audit confirms that the paper says so.
5. **Full repeat of notebook 45 (recommended, decision 1).** The frozen code of 45 (commit bd38e6d) runs again on all 40 streams, into a new folder. The saved files of 45 are not touched. Every policy total, alarm and threshold is compared. Counts per window and package versions are saved this time.
   * *Pass:* every total is equal, or lies inside the range that borderline rows of the forest allow (the rule of notebook 49).
   * This is a reproduction with the same data, streams and seeds. It is not new evidence and its p-values are not reported as a second result.

## 4. Part C: the manuscript

This part starts when the text for notebook 70 is written. Its files stay out of the public repository.

1. **Claims table.** One line per number or claim in the abstract, text, tables, captions and figures: the sentence, the source file and cell, the recomputed value, and a verdict (correct, wrong, not supported, wording).
2. **Tables and figures.** Built again from the saved files and compared with the ones in the manuscript.
3. **Wording.** "No evidence" is never turned into "no effect" or "equal". Labels stand beside every gain. Every use of the 73% has the 59% beside it. The matched schedule is called retrospective. Exploratory parts are called exploratory. Notebooks 46 to 49 and 70 are never called independent confirmation. All leave-out medians are given together where one is given.
4. **Appendix.** Source, version, licence and rows of every dataset, checked against the provider's page. If a licence cannot be confirmed, the appendix says so.

## 5. Part D: reproducibility index

1. `REPRODUCE.md`: for every notebook, the plan and its commit, the code commit, inputs with hashes, outputs, the recheck command, run time and status. A second table shows which notebook numbers belong to which paper (Paper 1: 29-34 and 50-69; Paper 2: 35-49, 70 and 71), with links to both repositories.
2. `DEVIATIONS.md`: every change against a frozen plan or pre-registration, with date, reason, and whether results had been read. It includes the notebook renumbering, addendum 1, the median delay supplement of 45 and the additions made after reading in 46, 47 and 48.
3. **Commit order.** For 45, 48, 49 and 70 the plan's commit is older than the code commit and than the results. The saved plan hash equals the file at that commit.
4. **Missing files.** The small tables of notebook 42, and `45_meta.json` and the two row-level event tables of 45, are added to the repository. The checkpoints and stream indices are too many for it. They are listed with their hashes and proposed for the archive release (decision 2).
5. `requirements.txt` from the versions recorded in 48, 49 and 70 (scikit-learn 1.6.1). For 45 and 46 the index says that the versions were not recorded, and whether the repeat in part B reproduced 45 with the recorded ones.
6. `README.md` brought up to date: contents, paths and notebook list.
7. **Clean start.** A fresh copy of the repository on another machine runs part A with only `requirements.txt` and the instructions in `REPRODUCE.md`.

## 6. Rules fixed in advance

| Finding | What happens |
|---|---|
| Counts, purchases, alarms | Must be equal exactly |
| p-values and exact fractions | Equal exactly. Other decimals within 1e-9 |
| A number in a report or in the manuscript is wrong, and the reading stays the same | Corrected with a dated note that shows the old and the new value |
| A result of H1 or S1-S5 changes, or any reading changes | **The audit stops and Sandesh is told first.** Nothing is corrected before Sandesh has decided |
| The repeat of 45 differs beyond the borderline range | Same as above. The original result stays the reported one until the cause is known, and both are disclosed |
| Something cannot be checked | Reported as not checkable, with the reason. Never counted as passed |
| A check fails because the audit code is wrong | Fixed, and the failure is listed in the report |

Frozen files (`PREREG_45.md` and the approved plans) are never edited. No result file of an earlier notebook is overwritten. Every deliberate test of the audit code itself uses altered copies, and the audit must catch them.

## 7. Limits

* The audit is done with the help of the same tools that wrote much of the code. The recheck code is separate, but it is not an outside review.
* The cleaning of the raw datasets (notebooks 36 to 41) is checked by file hash from the cleaned files on. It is not run again.
* A successful repeat shows that the results can be reproduced with the same data. It says nothing about other data.
* The small number of active T1 streams (12 of 40) and the limited power stay as they are.

## 8. Order and time

1. Notebook 70 is closed, then this plan is approved and frozen.
2. Part A and the notebook for part B are written and tested on synthetic streams and altered copies.
3. Sandesh runs the notebook. The first run of 45 took about 70 minutes, so the repeat should take about as long on a similar machine. The other checks of part B are not measured yet.
4. Part D, then part C when the manuscript text is complete. The report is `results/71/RESULTS_71.md`.
5. Sandesh closes 71, and the scope closes.

## 9. Decisions for Sandesh

1. **Repeat all of notebook 45 (recommended),** or only compare its saved totals. The repeat closes the three gaps of section 1 (runs never repeated, counts per window, package versions).
2. **Put the stream indices and checkpoints in the archive release (recommended),** or only list their hashes. The indices contain row numbers and labels, no traffic data. The licences are checked first.
