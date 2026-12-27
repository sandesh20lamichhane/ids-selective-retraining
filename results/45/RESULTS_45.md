# Notebook 45 results, as they stand (recorded 2026-12-27)

Run finished 18:02 UTC on 2026-12-27. Code bd38e6d, pre-registration d4d05f2 (frozen). All 40 streams ran, and no
control was skipped. The per-stream checkpoints and every output are in Drive `paper2_selective_retraining/results/45`;
the small tables are copied here. Reporting step (addendum 1, `45_main_report.ipynb`): run and checked on 2026-12-27; its tables are in `results/45/report/`.

## Checks made from the saved files (independently of the notebook)

* H1 recomputed from the exact d_i in `45_h1_dataset_differences.csv` with `src/paper2/stats.py` and with scipy's
  exact Wilcoxon on the 6 non-zero values: one-sided p = 0.71875 and two-sided p = 0.6875, both matching. HL
  −0.001105, CI [−0.01849, 0.01216], median d_i −0.000737.
* Event and control counts recounted row by row from `45_diag_event_rows.csv` and `45_diag_control_rows.csv`.

## Primary (H1, T1 vs budget-matched periodic)

**Not supported: no evidence of benefit.** One-sided p = 0.719 (n = 8, m = 6, 2 zeros, floor 1/64). Two-sided p =
0.688. Harm not declared (the CI includes 0). Median relative reduction −0.25%, below the 10% practical
threshold. d_i is positive in 2 datasets (CICIDS2017, CTU-13), negative in 4 (UNSW, TON, 5G-NIDD, Kitsune) and 0
in 2 (CSE-CIC-IDS2018, N-BaIoT).

**What H1 compares.** T1 bought labels in only 12 of 40 streams (27 purchases, 337.5 labels per stream on average,
86.5% of the 2,500 budget unused). A purchase needs a fire at window 28 or earlier; the event rows show such a fire
in 12 streams only. In the other 28 streams neither T1 nor its matched periodic comparator retrains, so both equal
the frozen model and the difference is exactly 0. H1 therefore rests on 12 streams, and CSE-CIC-IDS2018 had no
fire at all.

## Secondary (Holm across S1-S5): none significant

| Test | one-sided p | Holm p | Median difference |
|---|---|---|---|
| S1 non-inferiority vs full-label (BA, margin −0.01) | 0.996 | 1.0 | −0.153 (not non-inferior) |
| S2 fixed schedule − triggered | 1.0 | 1.0 | −0.143 (fixed schedule better) |
| S3 random-time − triggered | 0.5 | 1.0 | ≈0 |
| S4 replace − accumulate (two-sided) | 0.625 | 1.0 | 0 |
| S5 T2 periodic − T2 triggered | 0.688 | 1.0 | 0 |
| T0 robustness (not in Holm) | 0.844 | – | −0.0007 |

**S2 caution.** The fixed schedule always spends 2,500 labels; T1 spent 337.5 on average, about 7 times fewer. S2's
gap mixes timing with the number of labels, so it is not a timing comparison. The two-sided p = 0.0078 (floor)
favours the fixed schedule, but S2 is pre-registered as one-sided, and this is reported as a direction only.

Sensitivity (unseen vectors, no onset windows, drift windows only, lab level): same direction, none significant.

## Trigger diagnostics and controls (section 5a, descriptive)

* T1 detected 16 of 80 novel-family events (UNSW 3, TON 2, CICIDS2017 7, CTU-13 3, N-BaIoT 1; none in
  CSE-CIC-IDS2018, 5G-NIDD or Kitsune).
* Matched controls (no novel family): 15 of the 16 also fired in the control, at the same delay in 13; 1 was real
  only (CTU-13 stream 4, event A); 0 were control only. T2: every detection also fired in its control. T0: same
  pattern as T1. Controls estimate firing without a novel family; they do not show which detections the family caused.
* Quiet fires: T1 4 in 400 quiet windows (1 per 100), well below the pilot's 12 per 100.
* Relevance (fixed reference, frozen cost): the mean Spearman is positive in all 8 datasets for T1 (median 0.154,
  range 0.008-0.375; descriptive two-sided p = 0.0078, the floor). Pooled AUROC for degraded windows (frozen
  recall < 0.8): median 0.59, range 0.48-0.82. **The pilot's finding (Spearman 0.02, AUROC 0.39 on CIC-IoT-2023)
  does not carry over as stated:** on the 8 primary datasets drift scores rise with frozen error, weakly to
  moderately, while detection of novel families still cannot be told apart from the controls.

No trigger, test or design change follows from these results.

## Per-dataset results (report step, `results/45/report/`)

Built by the report notebook (addendum 1) from the saved nb45 checkpoints, without retraining; code d20aab1,
PREREG d4d05f2, nb45 code bd38e6d (`45r_meta.json`). Every p-value in `45r_tests.csv` equals nb45's
`45_tests.csv`; no dataset is missing from H1 or S1-S5.

H1 by dataset (`45r_h1_by_dataset.csv`): d_i = cost(periodic, T1) − cost(triggered, T1), mean of 5 streams;
r_i = d_i / cost(periodic). Positive = triggered cheaper.

| Dataset | Lab | d_i (exact) | r_i | T1 labels / stream | T1 events detected (of 10) |
|---|---|---|---|---|---|
| CICIDS2017 | CIC | +76/3125 (+0.0243) | +15.3% | 1,200 | 7 |
| CTU-13 | CTU | +2237/150000 (+0.0149) | +11.6% | 500 | 3 |
| CSE-CIC-IDS2018 | CIC | 0 | 0 | 0 (never fired) | 0 |
| N-BaIoT | Ben-Gurion | 0 | 0 | 200 | 1 |
| TON_IoT | UNSW Canberra | −221/150000 (−0.0015) | −0.5% | 100 | 2 |
| Kitsune | Ben-Gurion | −4493/300000 (−0.0150) | −3.3% | 200 | 0 |
| 5G-NIDD | Oulu | −11/500 (−0.0220) | −9.7% | 100 | 0 |
| UNSW-NB15 | UNSW Canberra | −6323/300000 (−0.0211) | −31.4% | 400 | 3 |

* Two datasets favour triggering, four favour budget-matched periodic, two are exact ties (zeros, dropped by the
  pre-registered rule, so m = 6). Median relative reduction −0.25%, below the 10% practical threshold.
* N-BaIoT is a tie although T1 bought labels there: budget-matched periodic retrained the same number of times,
  and the costs came out equal to the 12th decimal.
* The datasets where triggering helped are those where it detected most events (CICIDS2017 7/10, CTU-13 3/10).
  This is descriptive; it is not a test and no claim rests on it.
* Leave-one-dataset-out medians range −0.0015 to 0; leave-one-lab-out medians −0.0082 to 0 (`45r_tests.csv`).
  No subset reverses the direction.

Detection and controls by dataset (`45r_diag_dataset_events.csv`, `45r_diag_dataset_controls.csv`): matched
controls exist for all 8 datasets (10 pairs each, none unavailable). Over datasets (`45r_diag_over_datasets.csv`),
T1 detection rate median 0.15 (range 0-0.7); mean delay median 4.0 windows (1.7-7.0; 3 datasets with no
detection have no delay); quiet fires per 100 windows median 0 (0-4); no stream ran out of budget before event B.
**Median detection delay (supplement, added 2026-12-27 after the results were read).** Addendum 1 promised the
median and range over datasets of each dataset's median detection delay; the report table has only the mean
delay. Computed afterwards from the saved `45r_diag_dataset_events.csv` (no rerun) and saved as
`45r_diag_median_delay_supplement.csv`: T1 median 4 windows (range 1-7, 5 of 8 datasets with a detection); T2
median 2 (0-9, 6 of 8); T0 median 4 (1-7, 5 of 8). Datasets with no detection have no delay.
Degraded windows (frozen recall < 0.8) per dataset: 28-100 of 150 (`45r_diag_dataset_relevance.csv`).

Other report files: `45r_sensitivity.csv`, `45r_diag_tests.csv`, `45r_diag_control_pairs.csv` (one row per
event pair), `45r_s2_labels.csv`, `45r_operational_by_dataset.csv`, `45r_operational_over_datasets.csv`.

## S4 (memory) is only weakly informative (note added 2026-12-27, after the results were read)

Accumulating and replacing memory can differ only after a second purchase: with one purchase or none, both keep
the warm-up data plus the same labels. Counted from `45_per_stream_policy.csv` (T1 triggered, retrains per
stream): 0 retrains in 28 streams, 1 in 4, 2 in 4, 3 in 2, 4 in 1, 5 in 1 (27 purchases). So only 8 of 40 streams
could show a memory difference at all, and the two policies' costs differ in only 5 of them (4 datasets, hence
m = 4 in S4). S4's p = 0.625 therefore says almost nothing about memory. It must not be read as "memory has no
benefit"; it shows that this design, with this trigger, rarely gave memory a chance to matter.

## Scope of these findings

The three triggers (T0, T1, T2) are all built on per-feature KS statistics. The results describe these KS-based
triggers under this design; they do not show how other kinds of drift detectors (for example error-based or
model-uncertainty detectors) would behave.
