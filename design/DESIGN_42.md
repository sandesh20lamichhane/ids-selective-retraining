# Notebook 42 design for review (numbered 37 until 2026-12-27) (becomes the pre-registration)

Status: DRAFT for Sandesh's review, 2026-12-27. Replaces `DESIGN_36_draft.md`. After review and notebook 42's
checks, this text (with the check results filled in) is committed as `preregistration/PREREG_44.md`. That
commit's hash is pasted into notebook 44 before any model comparing policies is fitted.

Items marked **[REVIEW]** are choices Sandesh has not confirmed yet.

## 1. Datasets (frozen 2026-12-27)

| Role | Dataset | Lab |
| --- | --- | --- |
| Primary | UNSW-NB15 (full; sttl, dttl, ct_state_ttl removed) | UNSW Canberra |
| Primary | TON_IoT (full network files) | UNSW Canberra |
| Primary | CICIDS2017 (corrected) | CIC |
| Primary | CSE-CIC-IDS2018 (corrected) | CIC |
| Primary | HIKARI-2021 | Ferriyan et al. |
| Primary | CIDDS-001 | Hochschule Coburg |
| Primary | CTU-13 | CTU Prague |
| Primary | LITNET-2020 | Kaunas University of Technology |
| Primary | 5G-NIDD | University of Oulu |
| Robustness | CIC-IoT-2023, flood classes only (`Number` removed) | CIC |
| Robustness | Edge-IIoTset | Ferrag et al. |

That gives 9 primary datasets from 7 labs. No more datasets will be collected (Sandesh, 2026-12-27).

**Why Edge-IIoTset is robustness only (notebook 39, formerly 36D).** Every raw line has 63 fields. That shows the file is
structurally consistent, but it does not prove the columns are correctly aligned. Two timestamp anomalies in the
source file remain unexplained and will be disclosed: every DDoS-UDP row has an IP-like string in `frame.time`,
and MITM timestamps are numeric. After the identifier columns are removed, 2,219,201 rows reduce to 3,930
distinct feature vectors (3,598 after numeric text is spelled one way). Identical vectors also carry different
labels. For example, one vector covers 661,992 normal, 23,865 SQL-injection, 23,124 password and 15,362
DDoS-HTTP rows. Both counts come before final model encoding. Sandesh's audit of notebook 38 (formerly 36C) independently found 3,493 distinct
vectors in the saved file.

## 2. The one primary hypothesis

> Does drift-triggered selective retraining reduce cost-weighted classification error compared with periodic
> retraining under an identical labeling budget and memory policy?

* **Triggered policy:** the v3 KS trigger (`src/adaptation/trigger_v3.py`). Its reference is the warm-up benign
  rows. Its threshold comes from a benign calibration pool, and it fires after 2 consecutive exceedances.
* **Periodic policy, budget-matched:** if the triggered policy retrains *n* times in a stream, the periodic policy
  retrains *n* times at evenly spaced windows (window `round((j+1)·30/(n+1))` for j = 0 … n-1). Both policies
  start from the same warm-up model and follow the same rules: at each retrain they buy B = 500 labels, drawn
  uniformly from the window just seen (seeded). They keep the same memory: the warm-up data plus all purchased
  labels. They use the same random forest with the same seed. Each stream's total budget is 2,500 labels, so
  there are at most 5 retrains. **The only difference is when they retrain.** If the trigger never fires, both
  policies are the frozen model, and the stream difference is exactly 0 (a tie).
* **Outcome:** cost-weighted error per flow, (10·FN + FP) / flows, over the 30 monitored windows (quiet and
  drift). Using all 30 windows charges a policy for spending labels during quiet periods.
* **Unit and test:** the dataset mean of the 5 stream differences (periodic minus triggered), then an exact
  Wilcoxon signed-rank test over the 9 datasets at α = 0.05. With n = 9, the smallest attainable one-sided p is
  1/512. This is the only primary test, so there is no multiplicity correction.
* **Sidedness [REVIEW]:** one-sided (triggered better). The hypothesis predicts a direction, and a result in
  the other direction would not support any claim the paper makes. The exact two-sided p is reported next to
  it, and section 7 gives power for both. If you prefer a two-sided primary test, power at every effect size
  drops (section 7).
* **Consistency requirement (reported, not a second test):** the leave-one-dataset-out and leave-one-lab-out
  medians all stay above 0.

## 3. Secondary and exploratory analyses (labelled as such; Holm across the secondary set)

* **S1 [REVIEW]:** budgeted triggered retraining vs full-label cumulative retraining on balanced accuracy, with a
  non-inferiority margin of 0.01. The coordinator suggested keeping this. You have not confirmed it.
* **S2:** triggered vs random-time retraining with the same number of retrains and labels.
* **S3:** memory. Accumulating all labels vs keeping the warm-up data plus only the newest batch, at the same
  timing (triggered).
* **Exploratory:**
  * the primary comparison without the first window of each novel family (the onset windows);
  * drift windows only;
  * labels delayed by 1 and by 3 windows;
  * attack prevalence of 2% and 10%;
  * UNSW with the TTL features restored;
  * the lab as the unit;
  * the two robustness datasets;
  * budgets of 250 and 1,000 labels per retrain.

## 4. Operational outcomes (reported for every policy, dataset and stream)

| Metric | Purpose |
| --- | --- |
| Cost-weighted error (FN 10, FP 1; 1:1 and 100:1 as sensitivity) | Primary effectiveness |
| Labels consumed | Annotation efficiency |
| Retraining count and total fit time (seconds) | Computational burden |
| Recovery delay: windows from a novel family's onset until window recall first reaches 0.8 (capped at 10) | Adaptation speed |
| False alarms per 10,000 normal flows | Operational impact |
| Missed attacks per 1,000 attacks | Security impact |
| Quiet-period false fires of the trigger | Trigger reliability |

## 5. Stream construction ("controlled stream replay")

The streams are replayed under control, not in true chronological order. HIKARI and 5G-NIDD have no saved time
column. LITNET, CIDDS and CTU have out-of-order timestamps. The paper will use the phrase "controlled stream
replay".

* **Per stream:**
  * Warm-up: 10,000 benign rows plus 1,000 rows of the seen family.
  * Quiet stretch: 10 windows of 2,000 rows, 5% of them seen-family attacks.
  * Drift stretch: 20 windows of 2,000 rows at 5% prevalence. Novel family A comes in windows 1-10 and novel
    family B in windows 11-20.
  * In total, a stream needs 67,000 benign rows, 2,000 seen-family rows and 1,000 rows of each novel family.
* **Calibration pool:** one shared pool of 12,000 benign rows per dataset, used only for the trigger threshold
  and never scored. The benign total is 5 × 67,000 + 12,000 = 347,000, which fits the smallest dataset (CTU-13,
  356,433 benign).
* **Benign rows:** each stream takes a contiguous block of the saved order (time-sorted where a time column
  exists), so natural benign change stays inside a stream. No benign row appears in two streams or two segments.
* **Attack-family allocation rule [REVIEW]:**
  * A family can take a role only if it has at least 1,000 rows after the conflict rule in section 6.
  * Each stream gets an ordered pair of novel families (A, B), and no pair repeats.
  * The seen family is the largest remaining family not in that pair.
  * Pairs are chosen in a fixed order so that a family is short of rows as rarely as possible, then as
    evenly as possible across streams.
  * Attack rows are never reused anywhere. If a family runs short, rows are reused across streams, never
    within one, and the count is reported. A dry run on the family counts from notebook 38 (formerly 36C) needs **no reuse in any
    dataset**. HIKARI is the tightest, with 4 families, and it fits without reuse.
* **Assertions before any fit (notebook 42 saves the indices):**
  * every window has 2,000 rows and exactly 100 attacks;
  * no source row id appears twice across streams, segments or the calibration pool;
  * novel-family rows never appear in warm-up or quiet segments;
  * every policy is scored on the same rows.
* **Features:**
  * the identifier list and encoding from notebook 37 (formerly 36B);
  * family, label and time are never predictors;
  * UNSW sttl, dttl and ct_state_ttl are removed in code, with an assertion that they are absent;
  * CIC-IoT `Number` is removed;
  * ±inf becomes NaN, then the training-window median is filled in, refitted at each retrain (this covers the
    67 infinite `Rate` values in the CIC-IoT flood subset).

## 6. Label-conflict and overlap audit (notebook 42, before the design is frozen)

The audit runs on the final model feature matrix (after encoding) for all 11 datasets. It separates
benign-vs-attack conflicts from conflicts between attack families, because the first kind matters more for
binary detection.

* Distinct feature vectors as a share of rows.
* Share of attack rows, and of benign rows, whose vector also occurs with the opposite binary label.
* Unavoidable error floor from conflicting labels: for each vector, the minority count summed and divided by
  the number of rows (unweighted). Also the cost-weighted floor, min(10·attacks, benign) / rows.
* Conflicts between attack families (share of attack rows whose vector occurs with another family).
* Per family: rows, distinct vectors, share conflicting with benign.
* **Train/evaluation overlap per stream:** the share of evaluation rows whose vector already occurs in that
  stream's warm-up data. Separately, for novel-family rows, the share whose vector occurs as benign in the
  warm-up data.

**Rule fixed now, before the audit is run [REVIEW]:**

* A family whose rows conflict with benign at a rate above 20% cannot take a seen or novel role.
* After that, a dataset stays primary only if:
  * at most 5% of its remaining attack rows conflict with benign, and
  * it still has 3 or more families with enough rows for 5 streams.
* A dataset that fails moves to the robustness set, and the power statement is redone for the smaller n.

Repeated vectors *within* a label are kept, because flood traffic repeats naturally, and their train/evaluation
overlap is reported. An exploratory rerun builds streams from vector-deduplicated attack rows.

## 7. Power (design/power_sim_37b.py, the planned test with the 7-lab structure)

Model: stream difference = effect + dataset effect (including a shared lab effect) + noise, with 20% exact ties
(both policies retrain at the same windows). There are 5 streams per dataset and 2,000 simulations per setting.
The share of variance between datasets, ρ, is unknown, so the simulation spans ρ = 0.15 to 0.7. The effect is
stated in units of the SD of a dataset mean (dz_dataset) and, for comparison, in units of the stream-level SD.
**Labels like "medium" are not used, because they depend on which SD is meant.**

Power with 9 primary datasets and ρ = 0.5. Across ρ = 0.15-0.7, the values move by at most 0.04.

| dz_dataset | dz_stream | One-sided exact Wilcoxon | Plus LODO/LOLO consistency | Two-sided exact Wilcoxon |
| --- | --- | --- | --- | --- |
| 0.5 | 0.39 | 0.35 | 0.35 | 0.20 |
| 0.7 | 0.54 | 0.55 | 0.55 | 0.37 |
| 0.8 | 0.62 | 0.66 | 0.66 | 0.47 |
| 1.0 | 0.78 | 0.83 | 0.83 | 0.66 |
| 1.2 | 0.93 | 0.92 | 0.92 | 0.80 |
| 1.5 | 1.16 | 0.98 | 0.98 | 0.93 |

The smallest dataset-level effect with 80% power is 1.0 for the one-sided test and 1.2-1.3 for the two-sided
test. With 10 datasets the one-sided threshold is also 1.0, and the two-sided threshold is 1.1. The exact
two-sided test is more conservative than a normal approximation (about 0.32 at 0.5), because with n = 9 its
null distribution is coarse. An earlier message called 0.65 SD "medium". That label is withdrawn.

**What this means.** With 9 datasets, the one-sided test has 80% power only when the true advantage is at least
1.0 SD of the dataset-level differences. It has about 35% power at 0.5 SD, or 20% if the test is two-sided. Adding the leave-one-out consistency
requirement costs almost no power. The Edge dataset would not have changed this: 10 datasets give the same
threshold.

**Smallest effect of practical interest [REVIEW]:** a 10% relative reduction in cost-weighted error. The pilot
on CIC-IoT-2023 (one dataset) can show the within-dataset stream SD, but not the spread between datasets, so the
pilot is a **feasibility check only**. Its checks: the trigger fires, budgets match, the runtime fits Colab, and
the metrics are computed. Its result does not set the sample size. The paper will report the observed
dataset-level SD next to the effect, and it will say plainly that the primary test can detect only large,
consistent advantages.

**With the 6 datasets left after notebook 42's rule (4 labs, ρ = 0.5; `power_sim_37b.py`, labs mapped explicitly):**

| dz_dataset | One-sided | Plus LODO/LOLO | Two-sided |
| --- | --- | --- | --- |
| 0 (false-positive rate) | 0.052 | 0.052 | 0.019 |
| 0.5 | 0.26 | 0.26 | 0.11 |
| 0.8 | 0.48 | 0.48 | 0.24 |
| 1.0 | 0.63 | 0.63 | 0.35 |
| 1.2 | 0.75 | 0.75 | 0.47 |
| 1.5 | 0.89 | 0.89 | 0.63 |

Across ρ = 0.15-0.7, the one-sided false-positive rate is 0.052-0.062 with 6 datasets and 0.047-0.065 with 9.
The shared lab effect pushes it slightly above 5%. These numbers agree with Sandesh's independent simulation
(100,000 runs: 0.625 at 1.0, 0.891 at 1.5, false-positive rate 0.054).

## 8. Notebook plan

* 42: label-conflict and overlap audit, stream indices with assertions, power.
* 43: the pilot on the
  CIC-IoT-2023 flood subset (feasibility only), run after this design is reviewed.
* 44: main comparison, after `PREREG_44.md` is committed.
* 45: robustness.
* 46: final statistical audit.

## 9. Results of notebooks 42 (run 1, then numbered 37) and 40 (formerly 37B)

* **Order of events.** The conflict thresholds (section 6) were committed in bef5c17 before notebook 42 (then numbered 37) ran.
  Sandesh had not yet confirmed them in words when he ran it. Notebook 42 (run 1) applied them unchanged. Primary
  set by the rule: UNSW-NB15, TON_IoT, CICIDS2017, CSE-CIC-IDS2018, CTU-13 and 5G-NIDD, so 6 datasets from 4
  labs. HIKARI-2021, LITNET-2020 and CIDDS-001 failed. CIDDS failed only on the family count: 2 usable families
  remain.
* **Notebook 40, formerly 37B** (Sandesh chose "keep the rule, check cleaning first") traced the conflicts to the raw files.
  Our loaders caused none of them.
  * *LITNET-2020:* the twins differ in source address and ports, so they are different flows. Only 11
    informative features remain. Flood flows look like normal single-packet flows. This is a property of the
    data, and LITNET stays robustness-only, as the reading written before the run says.
  * *HIKARI-2021:* the conflicting attack rows have benign twins (mostly HIKARI's own "Benign" category) with
    **identical model features** on all 81 features, host and ports included. The raw records are **not**
    identical: they differ in the record id (`uid`) and the row number. Notebook 40's step 3, the test written before
    the run, found 0% identical records. Under that written reading, the twins are different records, so
    HIKARI stays robustness-only **as the written rule says**. The evidence shows identical features. It does
    not show identical underlying flows, and the paper will claim only identical features. No label is
    reassigned (Sandesh, 2026-12-27).
* **Side finding:** HIKARI's `originp` and `responp` (ports) are not on the identifier list, so they remain
  model features. They are removed for all HIKARI robustness runs.
* **Power bug (found by Sandesh):** notebook 42's power cell had a lab mapping only for 8, 9 and 10 datasets.
  With 6 datasets it silently treated each dataset as a separate lab. The power cell now takes the lab of each
  primary dataset from the roles table, and it stops if a dataset has no lab. `power_sim_37b.py` raises an
  error for an unmapped count. With the 4-lab structure, the simulated one-sided false-positive rate is
  slightly above 5% (Sandesh: 5.4% over 100,000 simulations). The shared lab effect inflates it, and the paper
  will report this.
* **More datasets (Sandesh chose "screen 2-3 more", 2026-12-27):** candidates from new labs are screened in
  notebook 41 (formerly 37C) by the same committed rule and thresholds, unchanged. They are added **after** notebook 42's
  conflict check was seen, but **before any model comparison**, and the paper will say so.
* **Notebook 41 result (Sandesh, 2026-12-27):** Kitsune and N-BaIoT both pass 36B's eligibility rule, with no
  column flags.
  * Kitsune: 9 captures, 115 features, maximum single-feature AUC 0.75, 847,370 benign rows saved.
  * N-BaIoT: 9 devices, 10 attack families, maximum single-feature AUC 0.97, 386,792 benign rows saved (the 5
    streams need 347,000).
  * Notebook 42 applies the conflict rule to both.

## 10. Notebook numbering (changed 2026-12-27, before any model comparison)

Paper 2's notebooks are now numbered in the order they run, with no letter suffixes. Earlier commits, messages
and result folders use the old numbers. Saved outputs stay in their old `results/<old number>/` folders.
Notebooks from 42 on write to `results/<new number>/`.

| New | Old | Notebook |
| --- | --- | --- |
| 35 | 35 | adaptation audit |
| 36 | 36 | dataset check |
| 37 | 36B | dataset fixes |
| 38 | 36C | extra datasets (LITNET-2020, 5G-NIDD) |
| 39 | 36D | Edge-IIoTset parsing check |
| 40 | 37B | conflict source check (HIKARI, LITNET) |
| 41 | 37C | new-lab datasets (Kitsune, N-BaIoT) |
| 42 | 37 | design checks: conflict audit, stream indices, power (run 1 outputs in `results/37/`) |
| 43 | (planned) | feasibility pilot (CIC-IoT-2023) |
| 44 | 38 (planned) | main experiment, after `PREREG_44.md` |
| 45 | 39 (planned) | robustness |
| 46 | 40 (planned) | final statistical audit |

`design/power_sim_36*.py` and `power_sim_37*.py` keep their file names, because commits cite them.

## 11. Notebook 42 result (run 2, 2026-12-27 05:24 UTC): the primary set

* **The rule, unchanged, gives 8 primary datasets from 5 labs:** UNSW-NB15 and TON_IoT (UNSW Canberra),
  CICIDS2017 and CSE-CIC-IDS2018 (CIC), CTU-13, 5G-NIDD, and Kitsune and N-BaIoT (Ben-Gurion).
* **Robustness:** CIC-IoT-2023 flood subset, Edge-IIoTset, HIKARI-2021, LITNET-2020, CIDDS-001.
* **Families excluded inside primary datasets** (more than 20% benign-conflicting):
  * TON scanning and ransomware;
  * CSE bruteforce;
  * 5G-NIDD udpflood.
* **Kitsune and N-BaIoT** have no benign/attack conflicts. Kitsune has 100% distinct vectors, N-BaIoT 61%.
* **Streams:** 5 per dataset for the 8 primary datasets and the CIC-IoT flood subset. All assertions passed, and
  no attack row was reused in any dataset.
* **Train/evaluation overlap:** the share of evaluation rows whose exact vector occurs in the stream's warm-up
  data is
  * 0-3% for UNSW, CICIDS, CSE, Kitsune and N-BaIoT;
  * 22% for TON, 37% for CTU and 46% for 5G-NIDD (mostly repeated benign vectors).

  In CTU-13, 21% of novel-family rows match a warm-up attack vector, so its "novel" families are partly seen
  already. This is reported, and the exploratory vector-deduplicated rerun (section 6) covers it.
* **Power for the planned test** (8 datasets, 5 labs, 20% ties, exact Wilcoxon on dataset means):

| dz_dataset | One-sided (ρ = 0.15-0.7) | Two-sided (ρ = 0.15-0.7) |
| --- | --- | --- |
| 0 (false-positive rate) | 0.046-0.049 | 0.022-0.027 |
| 0.5 | 0.30-0.31 | 0.19-0.20 |
| 0.8 | 0.52-0.59 | 0.38-0.44 |
| 1.0 | 0.70-0.73 | 0.57-0.60 |
| 1.2 | 0.81-0.89 | 0.70-0.78 |
| 1.5 | 0.94-0.96 | 0.86-0.90 |

  The one-sided test reaches 80% power at a dataset-level effect of about 1.1-1.2 SD, and the two-sided test at
  about 1.3 SD. The smallest attainable one-sided p is 1/256.
