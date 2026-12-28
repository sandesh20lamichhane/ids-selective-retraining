# Notebook 71: final audit, results

**Run by Sandesh on 2026-12-28, 16:23 to 18:12 UTC, in one session on 8 cores. Reviewed and closed by Sandesh on 2026-12-28, with the two wording corrections listed in section 8.** Code commit 1ecf6b9, plan `design/PLAN_71.md` frozen at fe3c609. An audit of notebooks 42 to 49 and 70. It adds no experiment, dataset, detector or test, and the repeat is not new evidence: same data, same streams, same seeds. Notebook 45 stays the primary analysis with its original result files.

## 1. Main results

1. **Notebook 45 was repeated in full and reproduced exactly.** 40 of 40 streams, 440 policy runs with every trigger, control and per-window record: 840 of 840 compared items are exactly equal. H1 and S1 to S5 have the same p-values, Holm values and conclusions.
2. **All 19 checks of the datasets passed.** No row is used twice where it must not be, no missing cell exists in the streams, and replacing all later data changed nothing earlier.
3. **All saved results that were recomputed agree.** Two of 42 checks in the notebook ended with an error of the check script, not of a result (section 5). After correction of the two scripts both pass.
4. **The stop rule of the plan does not apply.** No result and no reading changes.

## 2. The repeat of notebook 45

| Compared with the saved records | Number | Exactly equal |
|---|---|---|
| Policy runs (11 policies, 40 streams) | 440 | 440 |
| Trigger runs: threshold, scores, alarms, purchases | 120 | 120 |
| Matched controls | 120 | 120 |
| Scores against the fixed reference | 80 | 80 |
| Frozen model, counts per window | 40 | 40 |
| Shares of unseen rows | 40 | 40 |

* Totals over the 440 runs: 392,330 false negatives and 1,119,864 false positives in both runs. The sum of absolute differences is 0.
* 19,375 predictions (1,290 of attack rows and 18,085 of benign rows, in 217 of 440 runs) had a forest probability of 0.5 up to rounding. The same row is counted once for each policy. These could have changed between runs. No total did. Notebook 45 did not save the predictions of single rows, so nothing is claimed about single predictions.
* The runs behind S1 (full labels) and S4 (newest labels only) were repeated for the first time. The others had been repeated at least in part by notebooks 49 and 70, also without a difference. The counts per window are now saved for all 440 runs (`repeat45/71_window_counts.csv.gz`).

| Test | p, notebook 45 | p, repeat | Holm, both |
|---|---|---|---|
| H1, periodic minus triggered, T1 (primary) | 0.71875 | 0.71875 | not in Holm |
| S1, non-inferiority to full labels | 0.99609 | 0.99609 | 1 |
| S2, fixed schedule minus triggered | 1 | 1 | 1 |
| S3, random time minus triggered | 0.5 | 0.5 | 1 |
| S4, newest only minus all (two-sided) | 0.625 | 0.625 | 1 |
| S5, periodic minus triggered, T2 | 0.6875 | 0.6875 | 1 |
| T0, robustness | 0.84375 | 0.84375 | not in Holm |

All 11 tables with tests, sensitivity and diagnostics are equal in every cell. The two-sided values, medians, harm flags and the 10% benchmark are equal too.

## 3. The datasets

* **Inputs.** The SHA-256 of all eight cleaned files and all eight stream files are those that notebooks 42 and 45 recorded.
* **Rows by number (64 of 64 checks).** No row number twice in a stream or in two streams. Calibration rows are benign and in no stream. Control rows are in no stream and are used once. Every window has 2,000 rows with 100 attacks, the known family comes before window 10, and one new family follows in each half.
* **Missing values.** The 40 streams have no missing cell in any of their features, so the rule for filling them was never used in notebook 45.
* **Future data.** In two streams (CICIDS2017 stream 4 with the most T1 purchases, UNSW-NB15 stream 0 with none) all rows after window 9, 14 or 24 were replaced. In 60 of 60 runs nothing up to that window changed, and in 60 of 60 something later did. The matched and random-time schedules are left out because they are retrospective by design: they use the number of purchases of the whole stream.
* **Equal feature vectors under different row numbers.** The four shares of notebook 42 are reproduced. These overlaps are known, and nothing was repaired. Means over the five streams:

| Share | UNSW-NB15 | TON_IoT | CICIDS2017 | CSE-CIC-IDS2018 | CTU-13 | 5G-NIDD | Kitsune | N-BaIoT |
|---|---|---|---|---|---|---|---|---|
| Evaluation rows whose vector occurs in the warm-up | 1.8% | 22.1% | 1.6% | 2.1% | 37.3% | 45.8% | 0.0% | 2.6% |
| Evaluation rows that repeat an earlier vector of the stream's evaluation | 11.4% | 42.9% | 3.0% | 4.9% | 45.9% | 78.4% | 0.0% | 4.1% |
| Evaluation rows whose vector occurs in another stream | 3.7% | 27.4% | 7.0% | 14.1% | 54.8% | 71.8% | 0.0% | 4.8% |

"Disjoint" therefore means disjoint rows and not disjoint content. In 5G-NIDD, CTU-13 and TON_IoT the five streams share many vectors, which is one more reason why the dataset, and not the stream, is the unit of the primary inference.

## 4. Recomputation of all saved results

`audit/71_audit.py`, run on a fresh copy of the repository in Colab, once alone and once with the result folders on Drive:

* The rechecks of notebooks 45 (34 checks), 48 (19), 49 (21) and 70 (27) passed. For 46 and 47 see section 5.
* The ledger has 71 rows: 70 tests and one supplementary value, the harm flag of MMD with R1 in notebook 70. The unit is the dataset in 68 rows, the stream in two robustness comparisons of notebook 46 (UNSW-NB15 with TTL, CIC-IoT-2023) and the laboratory in one sensitivity analysis of notebook 45. Every p-value is one that its nonzero differences allow, and every Holm value was recomputed inside its own family. The smallest adjusted value in the planned families is 0.375. The supplementary one is 0.1875. No planned test is below 0.05 in its planned direction, except the descriptive relevance rows of notebook 45.
* Every zero difference has a reason: 1,291 zero stream differences in 51 comparisons, most of them because no labels were bought.
* Labels are equal in all 920 pairs that are called matched, no run buys more than 2,500 labels, and purchase window plus label delay is at most 28.
* The notebooks agree with each other wherever the conditions are the same, for example 5,160 windows of 49 and 70 and 348 runs of 45 and 70.
* Commits, plans and hashes: the frozen plans are unchanged since their approval, the released notebooks pin the code that ran, and the frozen code is unchanged since notebook 45. The table with all commits and times is `audit_with_drive_files/71_provenance.csv`.
* 89 result files are identical to their originals on Drive. `45_tests.csv` lacks two columns, and seven files have no original there because they were made after the runs.

Added after the run, both without `src/`:

* `audit/71_recheck.py`: the results of this notebook again from its saved counts, scores and tables, 24 of 24 checks passed.
* `audit/71_report_numbers.py`: 567 numbers printed in the main tables and main statements of `RESULTS_45.md` to `RESULTS_70.md` against the saved files, at the printed precision. All agree. Other numbers in the running text of the reports were not covered by this script.

## 5. Two errors in check scripts

The notebook ended with "PART A needs attention" for notebooks 46 and 47. Both comparisons with the results had passed. The scripts then stopped with an error of their own.

| Script | Error | Correction | After the correction |
|---|---|---|---|
| `audit/46_recheck.py` | All 24 comparisons passed. A later line that only prints a value failed, because pandas returns a plain number when the package bottleneck is installed, as in Colab | That line works with both kinds of number | 24 of 24, with and without bottleneck |
| `audit/47_recheck.py` | 19 checks passed. The last one reads the private files per stream and stopped at small files for other prevalences in the same folder | Only the 40 stream files are read | 20 of 20, on the 40 stream files |

The release tests did not find them. The first appeared only with bottleneck, which the test environment did not have. The second needs the private files, and the test had listed it as unavailable.

`audit/71_audit.py` was run again with the corrected scripts, outside Colab: 38 passed and 0 failed. Five could not be checked there: four need the private files of notebook 46, and one compares the copies with the originals on Drive. All five had passed in Colab. So every check has passed at least once, but not all in a single run.

The files in this folder are the original output of the notebook, including the two failures.

## 6. Limits

* An exact repeat shows that the saved results follow from the code and the data. It does not show that the design or the data are right.
* The package versions of the first run of notebook 45 were not recorded. The versions of the repeat are in `environment_71.txt`.
* The cleaned files were taken as they are. Notebooks 36 to 42 were not run again.
* The future-data test covers two streams, three positions and the policies that do not look back.

## 7. Files

`71_meta.json` (commits, hashes, versions, checks, verdict), `repeat45/` (the repeat and its comparison), `71_row_checks.csv`, `71_equal_vectors.csv`, `71_missing_summary.csv`, `71_missing_by_feature.csv.gz`, `71_future_data.csv`, `audit_with_drive_files/` and `audit_repository_only/` with their printed output, `environment_71.txt`.

## 8. Closure and wording corrections

Closed by Sandesh on 2026-12-28 after a separate recalculation of the exact p-value of H1 (0.71875) and a review of this report, both corrected scripts and the result tables. The check of the private files of notebook 47 was not repeated independently. No experiment and no model training is needed again. The first version of this report is commit b7d4719. **No result file and no reading changed.**

| Section | Before | Now |
|---|---|---|
| 3 | The dataset is "the unit of every test" | The unit of the primary inference. Two rows of the ledger use streams and one uses laboratories |
| 4 | "70 tests in the ledger" | 70 tests and one supplementary value, 71 rows |
| 4 | "The smallest adjusted value is 0.375" | That holds for the planned families. The supplementary value is 0.1875 |

**Stream files.** Sandesh decided on 2026-12-28 that row numbers, labels and binary checkpoints stay private until the permission to redistribute them is confirmed. Row numbers alone could reveal labels: the warm-up lists 10,000 benign rows before 1,000 attack rows, the order inside each window follows from a published seed, and the attack families of every stream are in `results/42/42_stream_plan.csv`.
