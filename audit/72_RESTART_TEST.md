# Notebook 72: test before release

Run on 2026-12-28 with the real stream tables and **invented** features, marks and notebook 45 records. No real result was produced.

* Stopped after 4 streams and again after 9 saved parts, then finished: finished parts were loaded and nothing was computed twice.
* Original labels: every policy, threshold, score, alarm and purchase equal to the invented record.
* One stream moved its purchase windows because of the new warm-up labels; the old windows were run beside it. The code for old windows was also forced in three streams that did not move and gave the main version again.
* One altered purchase window in a saved record: the notebook stopped after the original labels and wrote no new-label result.
* `tests/test_main72.py`: 11 tests on synthetic data, all passed.

Not tested: the running time on the real data.
