# ids-selective-retraining

Code and results for the study **"When does selective retraining help intrusion detection under a label budget?"** by Sandesh Lamichhane.

The study asks when a network intrusion detector should be retrained after drift, how many labels it needs, and whether any gain comes from *when* the detector retrains or from *which labels it keeps*.

## Relation to ids-drift-localization

This repository grew out of the adaptation notebooks (16-22, 26, 27) of
[ids-drift-localization](https://github.com/sandesh20lamichhane/ids-drift-localization), the code for a companion study on feature-level drift localization. The two studies ask different questions and are reported separately.

- `src/` is copied from ids-drift-localization at commit `74391afaac1959d8e84b05931d89861df5521a5f` (files: `src/adaptation`, `src/streaming`, `src/monitoring`, `src/utils/seeding.py`), unchanged.
- `legacy_results/` holds the saved results of notebooks 16-22, 26 and 27 from the same commit, and the planning notes (addenda A3-A6) written for notebooks 26 and 27. Those notes have no recorded date or commit, so they are kept as planning records, not as verifiable pre-registrations.

## Status

The main experiment (notebook 45) was pre-registered and is the primary analysis. Notebook 46 holds its robustness checks. Notebooks 47, 48, 49 and 70 are exploratory: they were designed after earlier results had been read. Notebook 71 is the final audit and adds no experiment. Notebook 72 is a post hoc sensitivity analysis of the label of "Attempted" flows in the two CIC datasets; the conclusion below did not change (`results/72/RESULTS_72.md`).

**Main result.** On eight datasets there was no evidence that retraining at drift alarms gives a lower cost-weighted error than retraining on a budget-matched periodic schedule (one-sided p = 0.719, median relative reduction -0.25%). This is not evidence that the two are equal. Details are in `results/45/RESULTS_45.md`. A full repeat of this experiment in notebook 71 gave exactly the same results (`results/71/RESULTS_71.md`).

## Contents

| Path | What it is |
| --- | --- |
| [`REPRODUCE.md`](REPRODUCE.md) | How to check and repeat the results, with every notebook, its plan, code commit, results and recheck |
| [`DEVIATIONS.md`](DEVIATIONS.md) | Changes against the plans, later additions and corrections |
| `preregistration/` | Pre-registration of notebook 45 (frozen) and its reporting addendum |
| `design/` | Dataset and stream design, trigger diagnostics, power simulations, and the plans of notebooks 46 to 49 and 70 to 72 |
| `notebooks/` | Notebooks 35 to 49 and 70 to 72, each with the script that builds it |
| `src/paper2/` | Triggers, detectors, policies, tests and the code of each notebook |
| `results/` | Result tables and one report per notebook (`RESULTS_NN.md`) |
| `audit/` | Rechecks that do not use `src/`, the final audit, and release tests on synthetic data |
| `tests/` | Unit tests |
| `legacy_results/`, `audit/35*` | Results of the earlier draft and their audit. They are not evidence for the new study |

To check the saved results: `pip install -r requirements.txt`, then `python audit/71_audit.py`.

## Data

The datasets are not redistributed here. The eight primary datasets are UNSW-NB15, TON_IoT, CICIDS2017 and CSE-CIC-IDS2018 (corrected versions), CTU-13, 5G-NIDD, Kitsune and N-BaIoT. CIC-IoT-2023 is used for the pilot, the trigger diagnostics and one robustness check. Sources, exclusions and the rule for label conflicts are in `design/DESIGN_42.md` and in notebooks 36 to 42.

## License

MIT, see `LICENSE`.
