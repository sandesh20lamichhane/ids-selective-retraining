# ids-selective-retraining

Code and results for the study **"When does selective retraining help intrusion detection under a label budget?"** by Sandesh Lamichhane.

The study asks when a network intrusion detector should be retrained after drift, how many labels it needs, and whether any gain comes from *when* the detector retrains or from *which labels it keeps*.

## Relation to ids-drift-localization

This repository grew out of the adaptation notebooks (16-22, 26, 27) of
[ids-drift-localization](https://github.com/sandesh20lamichhane/ids-drift-localization), the code for a companion study on feature-level drift localization. The two studies ask different questions and are reported separately.

- `src/` is copied from ids-drift-localization at commit `74391afaac1959d8e84b05931d89861df5521a5f` (files: `src/adaptation`, `src/streaming`, `src/monitoring`, `src/utils/seeding.py`), unchanged.
- `legacy_results/` holds the saved results of notebooks 16-22, 26 and 27 from the same commit, and the planning notes (addenda A3-A6) written for notebooks 26 and 27. Those notes have no recorded date or commit, so they are kept as planning records, not as verifiable pre-registrations.

## Contents

| Path | What it is |
| --- | --- |
| `audit/35a_static_audit.py` | Recomputes every number of the earlier draft from `legacy_results/` |
| `audit/35a_claims_audit.csv` | Its output: one row per claim, with the saved value and a verdict |
| `notebooks/35_adaptation_audit.ipynb` | Re-runs notebook 27's design with per-window instrumentation (false positives, label costs, onset window, stream independence) |
| `notebooks/build_nb35.py` | Generates notebook 35 |
| `notebooks/36_*.ipynb` to `42_*.ipynb` | Dataset checks, cleaning, label-conflict audit and stream design (each built by `build_nbNN.py`) |
| `design/DESIGN_42.md`, `design/DIAG_44.md` | Design and trigger-diagnostic protocol; the main experiment follows `preregistration/PREREG_45.md` |
| `src/` | Detector, KS monitor, hardened trigger and policy runners |

Run the static audit with `python audit/35a_static_audit.py legacy_results audit/35a_claims_audit.csv`.
Notebook 35 runs in Google Colab from the author's Drive copy of the code and data (UNSW-NB15), and writes to `phd_thesis/paper2_retraining/results/35/`.

## Pre-registration

New experiments (notebook 45 onward; notebooks 36-44 are data, design, feasibility and trigger checks) are pre-registered in `preregistration/` and committed before they run; each notebook records the commit hash of its pre-registration.

## Notebook numbering

Notebooks were renumbered on 2026-12-27 to follow the order they run (old 36B-36D became 37-39, old 37B and 37C became 40 and 41, old 37 became 42). The full table is in `design/DESIGN_42.md`, section 10.

## Data

CICIDS2017 and UNSW-NB15 are public datasets and are not redistributed here. See the companion repository for the corrected versions used.

## License

MIT, see `LICENSE`.
