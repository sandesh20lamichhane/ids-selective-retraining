# Deviations, additions and corrections

What changed against a frozen plan, what was added later, and what was corrected in a report. Times are commit times (UTC) or run times recorded by the notebooks. Frozen files are never edited, so `preregistration/PREREG_45.md` still says "Deviations: none yet". This file is where they are collected (`design/PLAN_71.md`, section 5).

**Which work was pre-registered.** Only notebook 45 (H1 and S1 to S5) and the list of robustness analyses in notebook 46. Notebooks 47, 48, 49 and 70 were designed after earlier results had been read. Their plans were fixed before each of them ran, but they are exploratory.

## 1. Before the main plan was frozen (d4d05f2, 2026-12-27 16:16)

These are disclosed in sections 5a, 6 and 7 of `PREREG_45.md`. All followed the pilot (notebook 43) or the trigger diagnostics (notebook 44), which used CIC-IoT-2023 only. No retraining policy of the new design had been run on a primary dataset. Results of the earlier draft on UNSW-NB15, CICIDS2017 and CSE-CIC-IDS2018 (`legacy_results/`, notebook 35) were known. They used another design, and none of them is used as evidence in the new study.

| Change | Reason |
|---|---|
| T1 replaces T0 as the primary trigger, T2 added | Threshold of T0 was calibrated on benign windows only, and gave false alarms in quiet windows of the pilot |
| No purchase after window 28, fixed schedule moved to windows 4, 10, 16, 22, 28 | A purchase in window 29 cannot change anything |
| Missing values filled with warm-up medians everywhere | An error returned 0 for all medians when the warm-up had no missing value (corrected in 53bae68) |
| Primary set changed until notebook 42, run 2 | The rule for label conflicts stayed the same. Datasets were screened and added before any model comparison on them (`design/DESIGN_42.md`, sections 6, 10 and 11) |
| Notebooks renumbered in the order they run (6d17939) | Table in `design/DESIGN_42.md`, section 10 |

## 2. Against the frozen pre-registration of notebook 45

| Date | What | Results already read? | Effect |
|---|---|---|---|
| 27 Dec, 16:53 | **Addendum 1**, reporting only: missing controls shown, separate counts of zeros and missing values, medians and ranges over datasets | No. Notebook 45 finished at 18:02 | Tables added. No test, seed or rule changed |
| 27 Dec, 18:45 | Median detection delay computed from saved tables. Addendum 1 had promised it, and the report table had only the mean | Yes | One descriptive table added |
| 27 Dec, 19:30 | Note that S4 says little about memory: only 8 of 40 streams could differ | Yes | Wording |
| 28 Dec | The final audit is notebook 71. `PREREG_45.md` calls it 47 | Yes | Number only. 47 became the analysis of the inactive trigger, and 48, 49 and 70 were added |
| 28 Dec | Package versions of the run of notebook 45 were not recorded | Yes | They cannot be recovered. Notebooks 48, 49, 70 and 71 record theirs |
| 28 Dec | The repository copy of `45_tests.csv` lacks two columns of the original (`lodo_medians`, `lolo_medians`) | Yes | Every other cell is identical. The missing medians are in `results/45/report/45r_tests.csv` |

No hypothesis, test, margin, seed, trigger or stream of notebook 45 was changed after the freeze.

**Announced and not run.** `design/DESIGN_42.md` (section 6) announced an exploratory rerun on streams built from attack rows without repeated vectors. It was not taken over into `PREREG_45.md` and was never run. `PREREG_45.md` has a sensitivity analysis on evaluation rows whose vector does not occur in the warm-up instead. That one was run, and it answers a narrower question: repeated vectors inside the evaluation windows stay in. Section 11 of the design file also refers to the rerun as if it would follow.

## 3. Notebook 46 (robustness, listed in the pre-registration)

| Date | What | Results already read? | Effect |
|---|---|---|---|
| 27 Dec, 19:28 | The reproduction check accepts up to 30 differing rows, because rows with a forest probability of exactly 0.5 can change between runs | Results of 45 yes, of 46 no | Stated in `PLAN_46.md` before the run |
| 28 Dec, 01:03 | Count of streams that stay inactive at all prevalences (25 of 37) | Yes | Exploratory, marked as not planned |

## 4. Notebooks 47, 48, 49 and 70 (exploratory)

| Notebook | What | Results already read? | Effect |
|---|---|---|---|
| 47 | Plan revised before the run (47b98ba) | Results of 45 and 46 yes, of 47 no | Measurements added |
| 47 | Comparison of the 28 inactive streams with the fixed schedule | Yes | Exploratory. The two policies differ in labels (0 against 2,500) |
| 47 | One count corrected from 10 to 12 (c4f47e6). Late alarm no longer called "not detected", and 55 events without alarm kept apart from it. A sentence on benign change removed | Yes | No reading changed |
| 48 | Two reporting notes added with the approval (0f79d1e). No setting changed | No | Difference between approved text and recorded approval shown in full by `audit/71_audit.py` |
| 48 | After the review: saturated C2ST thresholds, leave-out medians, alignment of the schedules (9, 19), sequence from separation to retraining. Three statements reworded | Yes | Exploratory tables `48_exploratory_*.csv`. The original tables are unchanged |
| 49 | One rounded value corrected from 0.00003 to 0.00001 (ef491c2) | Yes | No reading changed |
| 70 | Two-sided Holm value of 0.1875 for the harm flag of MMD with R1. It was not planned | Yes | Supplementary, kept apart from the planned one-sided tests |
| 70 | Five wording corrections, listed in section 10 of `results/70/RESULTS_70.md` | Yes | No result file and no reading changed |
| 70 | The frozen `PLAN_70.md` (section 5) says that losing the labels of family A costs nothing in the sudden streams. Those streams cannot measure it | Yes | Corrected in the report. The plan is not edited |

## 5. Notebook 71 (final audit)

The plan was followed. The full repeat of notebook 45 was exact and the stop rule did not apply (`results/71/RESULTS_71.md`).

| What | Results already read? | Effect |
|---|---|---|
| Two check scripts stopped with an error of their own after their comparisons had passed (`audit/46_recheck.py`, `audit/47_recheck.py`). Both corrected | Yes | No result changed. The original output with the two failures is kept. The corrected scripts pass |
| Because of this, no single run passed every check. The run in Colab passed 40 of 42, and the run after the correction passed 38 with 5 that could not be checked there and had passed in Colab | Yes | Stated in the report |
| Three statements of the report corrected at closure: the number of ledger rows, the unit of the tests, and the smallest adjusted value | Yes | Wording, listed in section 8 of the report |
| `audit/71_recheck.py` and `audit/71_report_numbers.py` were written after the run | Yes | Additional checks, all passed |
| Small tables and the meta file of notebooks 42 and 45 added to `results/42` and `results/45` | Yes | Copies of the original files, for checks that were unavailable before |

### A labelling choice that was not stated before

Found on 2026-12-28, after notebook 71 was closed, while the providers' pages were read for licence terms.

The corrected releases of CICIDS2017 and CSE-CIC-IDS2018 mark flows of an attack that show no malicious behaviour as "Attempted". Their [authors](https://intrusion-detection.distrinet-research.be/CNS2022/Dataset_Download.html) leave the treatment to the user and recommend the label benign when in doubt. This project counts these flows as attacks of the same family. That was decided in June 2026, before any experiment of this study, but no plan or report of this repository says so.

**How many rows.** The converted day files keep the mark, the cleaned files do not. `audit/71_attempted_count.py` followed every cleaned row back to its converted row and counted. Sandesh ran it on 2026-12-28 at commit 8b7afe1; the counts are in `results/71/attempted/`.

| | CICIDS2017 | CSE-CIC-IDS2018 |
|---|---|---|
| Converted data, before large families were thinned | 11,979 of 517,410 attack rows | 72,652 of 831,100, of which 70,589 are FTP brute force, which is not in the streams |
| Warm-up of the five streams | 7 of 5,000 | 23 of 5,000 |
| Evaluation windows of the five streams | 1,891 of 15,000 (12.6%) | 47 of 15,000 (0.3%) |
| Attack labels bought by T1 | 68 of 317 | none bought |

Nearly all of them are in two streams of CICIDS2017. Stream 3 has 1,526 of 3,000 (672 of 1,000 rows of slowhttptest and 854 of 1,000 of botnet, its two new attacks). Stream 2 has 347 of 3,000 (335 of 1,000 of slowloris). Streams 0, 1 and 4 have 18 of 9,000.

**What this can change.** `audit/71_attempted_bounds.py` uses saved results only and trains nothing. No experiment was repeated with the other label, so the effect on the size of the differences is not measured.

* H1, in the pre-registered direction (the trigger is better): for any difference that CICIDS2017 could have, the exact one-sided p lies between 0.719 and 0.969. The saved value, 0.719, is the lowest of these.
* H1 without CICIDS2017: p 0.9375, median difference -0.0015. Without both CIC datasets: p 0.9375, median -0.0082. With only the streams 0, 1 and 4 of CICIDS2017: p 0.719.
* 47 tests of notebooks 45, 48, 49 and 70 were checked in the same way. For any difference of CICIDS2017, the lowest p of a test outside a Holm family is 0.469 and the lowest value after Holm is 0.1875. If both CIC datasets could take any difference, these are 0.1875 and 0.141. No test can become significant in its planned direction.
* The two-sided harm flag is less protected. For H1 it cannot appear for any difference of CICIDS2017 (lowest two-sided p 0.094). For some exploratory detector configurations it could, and the one flag that exists (MMD with R1, gradual, unadjusted p 0.031) becomes 0.0625 without CICIDS2017.

**Correction.** The first version of this note (commits f265914 and 8b7afe1, 2026-12-28) gave a one-sided p of 0.094 for H1 without both CIC datasets. That was the wrong tail: it tests that the trigger is worse. In the pre-registered direction the value is 0.9375. Sandesh found the error. The reading, no evidence of an advantage of the trigger, is the same. The value was calculated separately for this note, so no saved test table was affected, and the documents hold no other p-value of this kind.

**Measured afterwards.** Sandesh then asked for one limited post hoc run with the other label (notebook 72, plan `design/PLAN_72.md` frozen at 07dfc29, run on 2026-12-28). In the 10 streams of the two CIC datasets, "Attempted" flows count as benign in training and evaluation. The original labels were reproduced exactly first. No alarm or purchase window moved.

* CICIDS2017: matched periodic minus T1 is +0.0201 instead of +0.0243. No stream changed its direction, but stream 2 became worse for T1 and stream 3 better. CSE-CIC-IDS2018 stays at 0, because T1 buys nothing there.
* H1 with these two values and the six unchanged datasets, descriptive only: one-sided p 0.844 (notebook 45: 0.719), median difference unchanged. No evidence of an advantage of the trigger, as before. With the other six datasets fixed, no two CIC values could have given support for H1 or a formal declaration of harm.
* Notebooks 46 to 49 and 70 were not repeated. For the tests of notebooks 48, 49 and 70 the bounds above remain. Details: `results/72/RESULTS_72.md`.
