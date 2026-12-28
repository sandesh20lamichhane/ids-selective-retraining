# Notebook 49: tests before release (2026-12-28, synthetic data only)

**Unit tests** (`tests/test_main49.py`): 3 of 3 passed with scikit-learn 1.10.0 and with the versions Colab used for notebook 48 (Python 3.13, scikit-learn 1.6.1, numpy 2.4.6). Both classifiers equal the frozen runner of notebook 45 window by
window, and every check that can stop a run was made to fail once. Among them: one miss moved from the quiet windows to the drift windows with the same total, and Sandesh's example of 20 borderline attack rows.

**Interruption and restart.** The cells of `notebooks/49_second_classifier.ipynb` (code commit 358a0f5) ran on 40 synthetic streams in two separate folders:

* **Uninterrupted:** one process, 40 stream computations.
* **Interrupted:** stopped four times in the middle of a stream: twice by hand (KeyboardInterrupt, then all cells again in the same session) and twice by SIGKILL (new process), after 3, 12, 20 and 31 finished streams.
  Each time the finished streams were loaded and only the stopped stream was started again.

Result: all 40 stream records identical, all 10 result files identical (fit times are not compared), metadata identical, no unfinished checkpoint left. The random forest replay reproduced every saved total, with no differences. A copy built without the
approval commit stops in its first cell.

For speed the forests had 8 trees instead of the pre-registered 100. Gradient boosting had the planned settings. Two assertions with facts about the real data (172 schedules with 12 active T1 streams, 52 degraded events) were relaxed for the synthetic
streams. The scripts are `49_restart_run.py` and `49_restart_compare.py` (paths of the test machine).
