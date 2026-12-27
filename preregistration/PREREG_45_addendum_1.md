# PREREG_45 addendum 1 (2026-12-27): reporting only

Dated and committed before any notebook 45 result was read. `PREREG_45.md` (frozen at d4d05f2) is not edited.

**What it changes: reporting only.** No data, stream, model, trigger, calibration, control, test, decision rule,
seed or hypothesis changes, and notebook 45 is not rerun or edited. A separate step,
`notebooks/45_main_report.ipynb` (code `src/paper2/report45.py`), reads notebook 45's saved stream checkpoints,
fits no model, and asserts that its p-values equal notebook 45's.

**Why.** Sandesh's review of notebook 45's analysis code (2026-12-27, 16:50 UTC) found that it did not report
everything that sections 3-5a require:

1. Control comparison: a dataset with no matched control pair was dropped silently and the table reported 0
   missing datasets. It is now listed as unavailable and counted as missing (section 5a).
2. Test tables lacked separate zero and missing counts. Every test now reports n, m, zeros and missing (section 3a).
3. Section 5a asks for dataset-level values with the median and range over datasets. Notebook 45 reported
   per-dataset values only. The report adds medians and ranges for every 5a measure: detection, missed, detection
   with budget, mean and median detection delay, quiet fires, budget used up before B, Spearman, pooled AUROC,
   control rates, rate differences, and the median delay difference.

Further gaps found when every table was checked against sections 3-5:

4. H1 per-dataset d_i and r_i with their range (section 3).
5. Labels used and unused budget next to S2 (section 4).
6. Operational outcomes per dataset, with the median and range over datasets (section 5). Notebook 45 gave the
   mean over all 40 streams.
7. Sensitivity subsets: a stream with no rows in a subset would have stopped notebook 45's sensitivity cell. The
   report leaves such a stream out of its dataset mean and counts it. This does not apply to H1, S1-S5, where a
   missing outcome still stops the analysis.

Tests: `tests/test_report45.py` (a dataset with no controls, undefined Spearman, event counts and delays, p-values
equal to the frozen tests, a subset with no rows).
