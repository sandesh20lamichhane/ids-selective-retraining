# Notebook 46: robustness results

Run by Sandesh in Colab on 2026-12-27 (20:44-21:49 UTC). Code f961fca; pre-registration d4d05f2; plan and reading
rules `design/PLAN_46.md`, committed before the run. **Every result here is robustness: none supports a claim alone.**

## Completeness

* 244 of 244 new stream runs finished in one session; no missing values, no failed cell.
* The prevalence rule gave exactly the pre-registered 37 streams. Dropped at every level, as planned: UNSW-NB15
  stream 3, TON_IoT stream 3, 5G-NIDD stream 3.
* Repeat of a notebook 45 stream (UNSW-NB15 stream 0): fires and purchases identical, 0 differing error rows.
  **Limit of this check:** T1 bought no labels in that stream, so it confirms the data, the trigger and the frozen
  model, not a retrained model. In addition, the frozen model's costs equal notebook 45's in all 40 streams in each
  of R3-R6. The retraining code is unchanged since the pre-registration commit.
* Independent recheck (`audit/46_recheck.py`, does not use `src/`; p-values also checked against scipy): all 12 test
  rows and every dataset difference match. FN and FP were recovered as integers from the per-stream tables. Four
  raw checkpoints were compared with the tables and agree.

## Results

Positive difference = triggered cheaper than budget-matched periodic. Notebook 45: p = 0.719, median −0.25%.

| Analysis | Better / worse / tie (datasets) | One-sided p | Two-sided p | Median relative change | Reading |
|---|---|---|---|---|---|
| R1 cost ratio 1:1 | 2 / 4 / 2 | 0.719 | 0.688 | −0.07% | consistent |
| R2 cost ratio 100:1 | 2 / 4 / 2 | 0.656 | 0.844 | −0.36% | consistent |
| R3 label delay 1 window | 2 / 4 / 2 | 0.578 | 1.000 | −0.26% | consistent |
| R4 label delay 3 windows | 2 / 4 / 2 | 0.500 | 1.000 | −0.27% | consistent |
| R5 250 labels per retrain | 3 / 3 / 2 | 0.719 | 0.688 | 0.00% | consistent |
| R6 1,000 labels per retrain | 2 / 4 / 2 | 0.656 | 0.844 | −0.17% | consistent |
| R7 prevalence 2% (37 streams) | 2 / 5 / 1 | 0.711 | 0.688 | −0.09% | consistent |
| R7 prevalence 5% (same 37, from nb45) | 2 / 4 / 2 | 0.719 | 0.688 | −0.31% | consistent |
| R7 prevalence 10% (37 streams) | 3 / 3 / 2 | 0.578 | 1.000 | 0.00% | consistent |
| R8 UNSW-NB15 with TTL, in the 8 datasets | 2 / 4 / 2 | 0.656 | 0.844 | −0.25% | consistent |

Directions only (streams of one dataset, not independent datasets):

* R8, UNSW-NB15 alone: 0 better, 2 worse, 3 ties (T1 bought labels in 2 of 5 streams). Relative change on the dataset
  −13%, against −31% without the TTL columns.
* R9, CIC-IoT-2023 flood: 1 better, 3 worse, 1 tie; one-sided p = 0.688 (attainable floor with 4 non-zero streams
  1/16).

"Consistent" means the fixed rule in PLAN_46 section 3: one-sided p ≥ 0.05, no harm, median relative reduction below
10%. It is not evidence that the two policies are equivalent. The analyses share streams, so they are not independent
confirmations.

## Descriptive notes

* Range of the relative change over the 10 dataset-level rows: CICIDS2017 +9% to +29% and CTU-13 +4% to +24% (always
  better); UNSW-NB15 −9% to −40%, 5G-NIDD −5% to −30%, Kitsune −0.1% to −7% (always worse); TON_IoT −0.7% to +2.6%;
  N-BaIoT −0.1% to 0; CSE-CIC-IDS2018 always 0, because T1 never bought labels there.
* T1 stays mostly inactive on the primary datasets: it bought labels in 12 of 40 streams in R3-R6, and in 10, 11 and
  12 of 37 streams at 2%, 5% and 10% prevalence.
* On CIC-IoT-2023 flood T1 was active (4 of 5 streams, 1,800 labels per stream on average) and still did not beat
  periodic in most streams. One dataset; no conclusion follows.
* Scope: T1 only, a KS-based trigger. Nothing here concerns other kinds of drift detector.

## Exploratory addition (2026-12-28, after the results were read)

Found by Sandesh, checked against `46_operational.csv`. **Exploratory: not planned in PLAN_46.** Of the 37 matched
streams, T1 bought no labels in 27 at 2%, 26 at 5% and 25 at 10% prevalence. The same 25 streams (67.6%) bought none at
all three levels, and they cover all 8 datasets (UNSW-NB15 3, TON_IoT 2, CICIDS2017 1, CSE-CIC-IDS2018 5, CTU-13 3,
5G-NIDD 3, Kitsune 4, N-BaIoT 4). Going from 2% to 10%, only CTU-13 stream 4 and TON_IoT stream 2 began to buy.
Low prevalence alone, within 2-10%, does not explain the inactivity. Notebook 47 examines why.
