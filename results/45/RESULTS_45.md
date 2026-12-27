# Notebook 45 results, as they stand (recorded 2026-12-27)

Run finished 18:02 UTC on 2026-12-27. Code bd38e6d, pre-registration d4d05f2 (frozen). All 40 streams ran, and no
control was skipped. The per-stream checkpoints and every output are in Drive `paper2_selective_retraining/results/45`;
the small tables are copied here. Reporting step (addendum 1, `45_main_report.ipynb`): not yet run.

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
