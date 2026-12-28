# How to check and repeat the results

There are three levels. The first needs only this repository.

| Level | What it shows | Needs |
|---|---|---|
| 1. Recompute | The reported tests and tables follow from the saved results | This repository |
| 2. Repeat | The models, alarms and errors come out again | The cleaned datasets, from a few minutes to about two hours per notebook |
| 3. Rebuild | The cleaned datasets follow from the providers' files | The original datasets (notebooks 36 to 42) |

## Level 1

```
pip install -r requirements.txt
python audit/71_audit.py
```

It takes less than a minute and writes its tables to `results/71/audit`. Every line says pass, FAIL or UNAVAILABLE. Unavailable means that a check needs a file which is not in the repository, and it is never counted as passed. With the result folders of the author's storage, use `python audit/71_audit.py --extra <folder>`.

A complete git history is needed (`git clone`, not a ZIP download), because some checks compare plans and code at earlier commits. For each main notebook, the commits of the approved plan, the approval, the code, the released notebook and the results are in `results/71/audit_with_drive_files/71_provenance.csv`.

Unit tests: `python -m pytest tests`. They fit many models on synthetic data and take well over ten minutes on 4 cores.

## Notebooks, results and checks

All notebooks run in Google Colab on a CPU and continue from the last finished part after a stop. Each fetches the code at the fixed commit in its first cells. The paths are in one settings block. Times are from the author's runs with 8 cores, except where noted.

| Notebook | Status | Plan | Code that ran | Results | Recheck without `src/` | Time |
|---|---|---|---|---|---|---|
| 36 to 41 | Datasets: cleaning, eligibility, sources of label conflicts | `design/DESIGN_42.md` | in the notebook | author's storage | | |
| 42 | Final datasets and streams | `design/DESIGN_42.md` | in the notebook | `results/42` (tables), author's storage (streams) | | |
| 43 | Pilot on CIC-IoT-2023 | `design/DESIGN_42.md` | 8690731 | `results/43` | | 144 s per stream |
| 44 | Trigger diagnostics on CIC-IoT-2023 | `design/DIAG_44.md` | 53bae68 | `results/44` | | |
| **45** | **Primary, pre-registered** | `preregistration/PREREG_45.md` | bd38e6d | `results/45` | `audit/45_recheck.py` | about 70 min |
| 45 report | Reporting only | Addendum 1 | d20aab1 | `results/45/report` | `audit/45_recheck.py` | minutes |
| 46 | Robustness, listed in the pre-registration | `design/PLAN_46.md` | f961fca | `results/46` | `audit/46_recheck.py` | |
| 47 | Exploratory: why the trigger stayed inactive | `design/PLAN_47.md` | dd75a76 | `results/47` | `audit/47_recheck.py` (complete only with private checkpoints) | 11 min |
| 48 | Exploratory: other detectors | `design/PLAN_48.md` | 0f79d1e | `results/48` | `audit/48_recheck.py` (needs private checkpoints) | 79 min |
| 49 | Exploratory: second classifier | `design/PLAN_49.md` | 358a0f5 | `results/49` | `audit/49_recheck.py` | 6 min |
| 70 | Exploratory: schedules, label budget, drift patterns, memory | `design/PLAN_70.md` | f852add | `results/70` | `audit/70_recheck.py results/70` | 127 min |
| 71 | Final audit and full repeat of notebook 45 | `design/PLAN_71.md` | 1ecf6b9 | `results/71` | `audit/71_audit.py`, `audit/71_recheck.py`, `audit/71_report_numbers.py` | 110 min |
| 72 | Post hoc sensitivity: "Attempted" flows as benign in the two CIC datasets | `design/PLAN_72.md` | 4751058 | `results/72` | `audit/72_recheck.py` (second part needs private checkpoints) | 8 min |

The notebooks are built by `notebooks/build_nbNN.py`. Release tests on synthetic data are described in `audit/48_RESTART_TEST.md`, `49_RESTART_TEST.md`, `70_RESTART_TEST.md`, `71_RESTART_TEST.md` and `72_RESTART_TEST.md`.

**Seeds.** Stream seed = 4500 + 10 × dataset number + stream. The random forest uses 100 trees, depth 12 and seed 42.

**A small source of variation.** The forest adds the probabilities of its trees in parallel. A row whose probability is exactly 0.5 can therefore be classified differently in two runs. Notebooks 49, 70 and 71 count such rows and give the range that they allow. The full repeat of notebook 45 in notebook 71 gave the same totals in every run.

## Notebook numbers of the two papers

The numbers are shared with a companion study, so there are gaps here.

| Numbers | Study | Repository |
|---|---|---|
| 0 to 28 | Earlier work for both | ids-drift-localization; results of 16 to 22, 26 and 27 are copied to `legacy_results/` |
| 29 to 34 and 50 to 69 | Drift localization | [ids-drift-localization](https://github.com/sandesh20lamichhane/ids-drift-localization) |
| 35 to 49, 70 to 72 | Selective retraining | this repository |

Notebooks 36 to 42 were renumbered once. The old numbers are in `design/DESIGN_42.md`, section 10.

## What is not in the repository

| Files | Why | What to do |
|---|---|---|
| Datasets, original and cleaned | Not redistributed | Get them from the providers and run notebooks 36 to 42. The SHA-256 of the cleaned files are recorded by notebooks 45 and 71 |
| Row numbers and labels of the streams (notebook 42) | Withheld until the permission to redistribute them is confirmed. Row numbers alone could reveal labels, because their order follows from the published code and seeds | Notebook 42 builds them again from the cleaned files, and their hashes can be compared. Another version of pyarrow can write the same rows with another hash |
| Binary checkpoints per stream | Kept privately by the author | The CSV files hold what the tests need. The few checks that need checkpoints are listed as unavailable |

A hash shows that a file is the same. It does not replace the file.

Changes against the plans are listed in [DEVIATIONS.md](DEVIATIONS.md).
