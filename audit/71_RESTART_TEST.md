# Release tests of notebook 71 (2026-12-28, synthetic data only)

Code: commit 1ecf6b9. Packages as in the runs of notebooks 48, 49 and 70 (scikit-learn 1.6.1, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3).

1. **Whole notebook, 8 made-up datasets, 40 streams, small forests (8 trees).** Records of "notebook 45" were made first with the frozen code, one thread, in separate processes. The notebook then ran with 4 threads and was stopped four times: by hand after 3 and after 14 checkpoints, and killed after 6 and after 17 (`audit/71_restart_run.py`). Each time it continued from the last finished part.
   * All 840 compared runs exactly equal (440 policy runs, 120 triggers, 120 controls, 80 fixed-reference scores, 40 frozen runs per window, 40 shares of unseen rows), although 392 predictions lay on the border of 0.5.
   * All 11 result tables equal, all seven tests equal, 19 of 19 dataset checks passed, nothing before the replaced windows changed in 6 of 6 future-data tests, while later windows changed in every run.
2. **Unit tests** (`tests/test_main71.py`): every check must fail once on an altered record. This includes a trigger that looks one window ahead, a warm-up model that has seen the last window, medians replaced by 0, a filling that ignores the medians, and rows used twice.
3. **Altered copies** (`audit/71_altered_copies.py`): 26 single alterations of result files, plans, frozen code and hashes, all caught by the check that should notice them. The unchanged copy passes. The checkpoints of notebook 46 were made up for this test, because the real ones are only on Drive.
4. **Real saved results, part A without the Drive files:** 36 checks pass, 0 fail, 10 are listed as unavailable. This is a first look at files that were already published, not the final result of the audit. The final run is the one in the notebook.
