# Notebook 46: robustness analyses (plan, committed before the run)

Written 2026-12-27, after notebook 45 finished and before notebook 46 runs. It implements only the list in
`preregistration/PREREG_45.md` section 5 ("Notebook 46"), frozen at d4d05f2. Nothing is added to that list.

**Status of every result in notebook 46: robustness.** None of these analyses supports a claim on its own. They
show whether the notebook 45 result (H1 not supported: one-sided p = 0.719, median relative reduction −0.25%)
changes when one setting changes. There is no Holm correction across them, because no claim rests on them. There
are 9 comparisons; even with no true effect, some chance of at least one p < 0.05 is expected, and they are
correlated because they share streams.

## 1. What stays fixed

* Code: `runner.py`, `triggers.py` and `stats.py` exactly as frozen at d4d05f2 (the notebook checks this).
  `src/paper2/main46.py` only builds the variant streams, calls `runner.run_stream`, and reuses the notebook 45
  analysis functions from `main45.py` (also checked unchanged since bd38e6d).
* Streams: the notebook 42 indices (sha256 checked against `42_meta.json`).
* Seeds: stream seed = 4500 + 10 × dataset index + stream, the same as notebook 45, so a variant differs from
  notebook 45 only in the setting it changes. CIC-IoT-2023 flood gets dataset index 8 (seeds 4580-4584).
* Trigger: T1 only (the primary trigger). Policies: frozen, triggered (T1) and its budget-matched periodic
  comparator. The comparison in every analysis is the H1 comparison: cost(periodic) − cost(triggered), cost =
  (10 FN + FP) / flows unless the analysis changes the ratio, dataset = unit (mean over its streams), exact
  Wilcoxon signed-rank from `stats.py` (one-sided, triggered better; two-sided p also reported), Hodges-Lehmann
  with its reference coverage, and the median relative reduction against the 10% practical threshold.

## 2. The analyses

| # | Analysis | How it is run | New model runs |
|---|---|---|---|
| R1 | Cost ratio 1:1 | From the notebook 45 checkpoints: FN and FP recovered exactly from the saved rates (checked: 10 FN + FP equals the saved integer total for every stream), cost = (FN + FP) / flows | none |
| R2 | Cost ratio 100:1 | Same, cost = (100 FN + FP) / flows | none |
| R3 | Label delay 1 window | `run_stream(delay=1)` on all 40 streams. A purchase at window t retrains at the end of t + 1; no purchase after window 27 | 40 |
| R4 | Label delay 3 windows | `run_stream(delay=3)`; no purchase after window 25 | 40 |
| R5 | 250 labels per retrain | `run_stream(per_retrain=250)`; budget stays 2,500, so up to 10 purchases | 40 |
| R6 | 1,000 labels per retrain | `run_stream(per_retrain=1000)`; budget stays 2,500, so at most 2 purchases (500 labels always unused) | 40 |
| R7 | Matched prevalence 2% / 5% / 10% | 37 streams (rule below). 2% and 10% are new runs; 5% is read from the notebook 45 checkpoints of the same 37 streams | 74 |
| R8 | UNSW-NB15 with sttl, dttl, ct_state_ttl restored | 5 UNSW streams with the three columns kept. Read two ways: UNSW alone (5 streams, descriptive), and H1 on the 8 datasets with this UNSW in place of the notebook 45 UNSW | 5 |
| R9 | CIC-IoT-2023 flood subset | 5 streams from `cic_iot_2023_flood_only.parquet`, loaded as in notebook 43 (flood families only, Number and Weight dropped). One dataset, so the 5 streams are the units of a descriptive test (floor 1/32) | 5 |

A reproduction check runs first: one stream (UNSW stream 0) at the notebook 45 settings through the notebook 46
code path. Trigger fires and purchases must be identical to the notebook 45 checkpoint (they use no model and no
labels), and so must labels and retrain counts. Error totals should be identical too, but one source of tiny
run-to-run variation was found while testing (2026-12-27): the pre-registered forest uses `n_jobs=-1`, and
scikit-learn adds the tree probabilities in parallel, so a row whose predicted probability is exactly 0.5 can be
classified differently in two runs. The check therefore allows at most 30 differing error rows (0.05% of 60,000
flows) per policy and prints the difference and the number of tie rows. Larger differences stop the notebook.
This variation also applies to notebook 45 itself; it is disclosed as a reproducibility note and is not
corrected, because the forest settings are frozen.

### R7 rule (from PREREG_45 section 5, applied as written)

* A window at prevalence p has round(2,000 p) attack rows and the rest benign.
* Fewer attack rows than notebook 42 (2%): the first rows of the window's own attack rows, in saved order (the
  saved order is already shuffled within each window). More (10%): the window's own rows, then rows of the same
  family that no notebook 42 stream uses, in one fixed random order per family (`default_rng(4600)`), handed out
  stream 0 to 4 and window 0 to 29, never twice.
* A stream is kept only if every family it uses has enough such rows at 10% without reusing any attack row. A
  stream that fails takes nothing from the pools. The rule is computed from the saved indices and the family
  column before any model runs. It must give exactly the set fixed in PREREG_45: drop UNSW-NB15 stream 3, TON_IoT
  stream 3 and 5G-NIDD stream 3. **If it gives any other set, the notebook stops.**
* Benign rows: 10% uses the first 1,800 of the window's own benign rows; 2% needs 1,960, so the 60 extra per
  window are the next benign rows of the stream's own benign slice in saved (time) order, after its 67,000 rows.
  If a slice has too few, the notebook stops.
* A window whose rows changed is shuffled once (`default_rng(4600 + 1000 × stream + window)`). At 5% the builder
  returns exactly the notebook 42 windows; the notebook asserts this for every stream.
* The warm-up (10,000 benign + 1,000 seen) and the calibration pool are unchanged. T1 is recalibrated at each
  prevalence, as its calibration windows copy the design prevalence (PREREG_45 section 2).
* Datasets stay the unit: UNSW, TON and 5G-NIDD have 4 streams at every level. The three levels are each tested
  as H1; no test across levels. 1% is not run.

## 3. How each result is read (fixed now)

For each of R1-R8 (8 datasets) the notebook reports n, m (non-zero differences), zeros, the one-sided and two-sided
exact p, the attainable floor, the median and range of the dataset differences, HL and its interval, the median
relative reduction, and for every dataset the sign next to its notebook 45 sign.

* **Consistent with notebook 45:** one-sided p ≥ 0.05, no harm (the harm rule of H1: two-sided p < 0.05, median
  < 0 and the HL interval below 0), and median relative reduction below 10%.
* **Differs:** anything else. It is reported as "under this setting only", with the setting named. It does not
  change the H1 verdict and is not a finding about triggered retraining in general.
* R9 (one dataset) and the UNSW-alone part of R8 are directions only: the 5 streams are not independent
  datasets, and the best possible p is 1/32.

### What can be predicted before running (so it is not mistaken for a result)

* In notebook 45, T1 bought labels in only 12 of 40 streams; in the other 28, periodic also buys nothing and the
  difference is exactly 0. R1 and R2 do not change the trigger, so those 28 streams stay exactly 0, and so does
  CSE-CIC-IDS2018 (T1 never fired). R1 and R2 can therefore have at most 7 non-zero datasets (the attainable
  one-sided floor is then 1/128). N-BaIoT, an exact tie at 10:1, may or may not stay tied at another ratio.
* R3 and R4 change only when labels arrive and the last purchase window; fires are unchanged up to window 25.
  Streams with no purchase stay at 0.
* R5 and R6 change how many purchases the budget allows (10 or 2), so a stream can buy more (R5) or fewer (R6)
  labels than in notebook 45, but only where T1 fires at all.
* R7, R8 and R9 change what the trigger sees (prevalence, features, dataset), so fires can change anywhere.

## 4. Outputs and run time

* Checkpoints: `results/46/checkpoints/<analysis>/<dataset>_<stream>.pkl`, one per stream and analysis, written as
  soon as the stream finishes. Re-running the notebook skips finished streams.
* Tables: `results/46/46_tests.csv` (one row per analysis), `46_by_dataset.csv` (d_i, r_i and the notebook 45
  sign per dataset and analysis), `46_operational.csv` (labels, retrains, false alarms per 10k benign, misses per
  1k attacks, recovery delays, quiet false fires per policy and analysis), `46_prevalence_rule.csv`,
  `46_meta.json`.
* Run time: 244 new stream runs plus the check. Each runs 3 policies with one trigger, against 11 policy runs and
  3 triggers in notebook 45. On synthetic data with the real forest settings, one run took about a tenth of a
  notebook 45 stream (2 streams, 5 purchases each). Notebook 45 took 45-220 s per stream, about 70 minutes in all,
  so notebook 46 should take about 45-90 minutes with loading, and up to about 2 hours if the ratio is worse on
  wide datasets.
* Checked before the run, from notebook 42's family counts and stream plan: the R7 rule drops exactly UNSW-NB15
  stream 3 (1,511 of 2,000 rows), TON_IoT stream 3 (1,052) and 5G-NIDD stream 3 (1,155), and every benign slice
  has the 1,800 spare rows that 2% needs (smallest: CTU-13, 1,886).
