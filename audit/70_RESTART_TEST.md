# Notebook 70: tests before release (2026-12-28, synthetic data only)

**Unit tests** (`tests/test_main70.py`): 6 of 6 passed with scikit-learn 1.10.0 and with the versions Colab used for notebooks 48 and 49 (Python 3.13, scikit-learn 1.6.1, numpy 2.4.6, pandas 2.2.3). The runs equal the frozen runner of notebook 45 window by window for a sample of schedules, for gradual and recurring streams, and for both memory settings. On the original
stream the detector code returns every saved score, alarm and purchase. The tables equal direct calculations, and every check that can stop a run was made to fail once.

**Whole notebook** (`notebooks/70_schedules_patterns_memory.ipynb`, code commit f852add): 40 synthetic streams, 120 parts, all cells. The saved results of the synthetic notebooks 45, 48 and 49 were reproduced without a difference.

**Independent recheck** (`audit/70_recheck.py`, own code, written before the real run): 27 of 27 checks passed on the synthetic result files. Three altered copies were caught: one attack moved from found to missed in one window, one changed Holm value and one changed detector score.

**Interruption and restart.** In a second folder, 14 of the 120 parts were removed and computed again. The run was stopped four times inside a part: twice by hand (KeyboardInterrupt, then all cells again in the same session) and twice by SIGKILL (new process), in 70A and in 70B.
Each time the finished parts were loaded and only the stopped part started again. Result: all 120 records identical, all 24 result files identical, metadata identical, no unfinished checkpoint left. The other 106 parts were loaded from the first run, so they do not test a restart.

A copy built without the approval commit stops in its first cell.

**Differences from the real run.** For speed the forests had 8 trees and not 100. Two facts about the real data (T1 active in 12 streams, C2ST with R0 saturated in 11) were not required. The synthetic windows were shuffled with another seed than notebook 42, so the expected attack positions were adapted in the
whole-notebook runs; the unit tests use the rule of notebook 42. Scripts: `70_restart_run.py`, `70_restart.sh`, `70_restart_compare.py` (paths of the test machine).
