# Notebook 48: interruption and restart test (2026-12-28, synthetic data only)

The cells of `notebooks/48_other_detectors.ipynb` (code commit 0f79d1e) ran on 40 synthetic streams in the format of notebook 42, in two separate folders:

* **Uninterrupted:** one process, 80 stream computations (40 for 48A, 40 for 48B).
* **Interrupted:** stopped four times in the middle of a stream: manual stop (KeyboardInterrupt, then all cells again in the same session) and SIGKILL (new
  process), once each in 48A and in 48B. 84 stream computations: only the four stopped streams were started again.

Result: all 80 stream records identical, all 15 result files identical, metadata identical. Times and memory (`48A_cost.csv`, `cost`, `seconds`, `fit_s`) are not
compared. No unfinished checkpoint was left. No empty-summary warning appeared.

For speed this test used 20 random calibration windows instead of 200, 200 oracle rows instead of 500 (limit of the synthetic data), and forests of 8 trees instead of
the pre-registered forest. The run on real data uses the planned values. The scripts are `48_restart_run.py` and `48_restart_compare.py` (paths of the test machine).
