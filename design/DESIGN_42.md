# Paper 2 design (notebook 42 checks; becomes PREREG_45.md)

Status: 2026-12-27. After the notebook 43 pilot, the trigger changes and notebook 44 diagnostics are specified in
`DIAG_44.md`, and `preregistration/PREREG_45.md` governs where the two differ. Replaces `DESIGN_36_draft.md`. After review and notebook 42's
checks, this text (with the check results filled in) is committed as `preregistration/PREREG_45.md`. That
commit's hash is pasted into notebook 45 before any model comparing policies is fitted.

Sandesh confirmed the open choices on 2026-12-27 (05:29 and 05:32 UTC), with the conditions written into
sections 2-4 and 7. Sections 9-11 record how the design got here.

## 1. Datasets (final, from notebook 42 run 2 under the unchanged rule)

| Role | Dataset | Lab |
| --- | --- | --- |
| Primary | UNSW-NB15 (full; sttl, dttl, ct_state_ttl removed) | UNSW Canberra |
| Primary | TON_IoT (full network files; scanning and ransomware excluded by the conflict rule) | UNSW Canberra |
| Primary | CICIDS2017 (corrected) | CIC |
| Primary | CSE-CIC-IDS2018 (corrected; bruteforce excluded by the conflict rule) | CIC |
| Primary | CTU-13 | CTU Prague |
| Primary | 5G-NIDD (udpflood excluded by the conflict rule) | University of Oulu |
| Primary | Kitsune | Ben-Gurion University |
| Primary | N-BaIoT (label = capture file) | Ben-Gurion University |
| Robustness (run) | CIC-IoT-2023, flood classes only (`Number` removed); also the feasibility pilot (notebook 43) | CIC |
| Audit only | Edge-IIoTset, HIKARI-2021, LITNET-2020, CIDDS-001 (failed the conflict rule) | 4 labs |

That gives **8 primary datasets from 5 labs, 40 primary streams**. No more datasets will be collected.

**The four datasets that failed the conflict rule** cannot form streams with 3 usable attack families: HIKARI and
LITNET keep 1 family, Edge and CIDDS keep 2. They are **not** run in the retraining experiments. The paper reports
them in the data-audit section, with their conflict rates, unavoidable error floors and per-family conflicts, as
datasets where binary detection is ill-posed once identifiers are removed. The robustness experiments (notebook 45)
use the CIC-IoT-2023 flood subset only.

**Edge-IIoTset (notebook 39).** Every raw line has 63 fields. That shows the file is structurally consistent, but
it does not prove the columns are correctly aligned. Two timestamp anomalies in the source file remain unexplained
and will be disclosed: every DDoS-UDP row has an IP-like string in `frame.time`, and MITM timestamps are numeric.
After identifiers are removed, 2,219,201 rows reduce to 3,930 distinct vectors (3,598 after numeric text is spelled
one way, before final model encoding). Identical vectors carry different labels.

**HIKARI-2021 (notebook 40).** The conflicting attack rows have benign twins with identical model features. The raw
records differ in the record id and the row number, so the evidence shows identical features, not identical flows.
No label is reassigned.

## 2. The one primary hypothesis

> Does drift-triggered selective retraining reduce cost-weighted classification error compared with periodic
> retraining under an identical labeling budget and memory policy?

* **Triggered policy:** the v3 KS trigger (`src/adaptation/trigger_v3.py`, run through `src/paper2/runner.py`).
  * Its reference is the warm-up benign rows. After a fire, the reference moves to the window that fired, as in
    notebook 26 v3.
  * Its threshold comes from the dataset's benign calibration pool, and it fires after 2 consecutive
    exceedances.
* **Primary comparator: budget-matched periodic** (Sandesh, 2026-12-27).
  * If the triggered policy buys labels *n* times in a stream, the periodic policy buys them *n* times, at
    evenly spaced windows (window `round((j+1)·30/(n+1)) − 1`, j = 0 … n−1).
  * Both policies start from the same warm-up model and follow the same rules. At each retrain they buy 500
    labels, drawn uniformly from the window just seen (seeded).
  * They keep the same memory: the warm-up data plus all purchased labels.
  * They use the same random forest with the same seed.
  * Each stream's total budget is 2,500 labels, so there are at most 5 retrains.
  * **The only difference is when they retrain.** If the trigger never fires, both are the frozen model, and
    the stream difference is exactly 0.
  * **This comparator is retrospective.** It uses the number of retrains the trigger eventually made in that
    stream, which a deployed system would not know in advance. It answers the timing question. It does not
    answer the deployment question, which the fixed-schedule baseline (S2) covers.
* **Outcome:** cost-weighted error per flow, (10·FN + FP) / flows, over the 30 monitored windows (quiet and
  drift). Using all 30 windows charges a policy for spending labels during quiet periods.
* **Unit and test:**
  * Take the dataset mean of the 5 stream differences (periodic minus triggered, so positive favours the
    trigger).
  * Test with an exact Wilcoxon signed-rank test over the 8 datasets at α = 0.05, one-sided.
  * Zeros are dropped (scipy's default). With n = 8, the smallest attainable one-sided p is 1/256.
  * This is the only primary test, so there is no multiplicity correction.
* **Why one-sided:** the hypothesis predicts a direction, and the only claim the paper would make from the primary
  test is that triggering *reduces* error. The exact **two-sided p is always reported next to it**.
* **Harm, judged in advance (secondary):** triggered retraining is reported as *harmful* if the two-sided exact
  test rejects (p < 0.05) with a negative median difference, and the 95% confidence interval of the
  Hodges-Lehmann shift lies entirely below 0. A negative but non-significant result is reported as "no evidence
  of benefit", never as equivalence.
* **Consistency (reported, not a second test):** the leave-one-dataset-out and leave-one-lab-out medians all stay
  above 0.
* **Statistical vs practical significance.** These are reported separately, and neither implies the other.
  * The practical threshold is a **10% relative reduction** in cost-weighted error.
  * Computation: for each dataset, r_i = (C_periodic,i − C_triggered,i) / C_periodic,i, using dataset means over
    the 5 streams. The threshold is met if the **median of r_i over the 8 datasets is at least 0.10**.
  * If a dataset has C_periodic,i = 0: r_i = 0 when C_triggered,i = 0, and otherwise r_i = −1, counted as harm.
    That dataset is also listed with its absolute difference.
  * A statistically significant result with median r_i below 0.10 is reported as "statistically significant,
    below the practical threshold".

## 3. Secondary and exploratory analyses (labelled as such; Holm across S1-S4)

* **S1, non-inferiority to full labels:** triggered (2,500 labels at most) vs full-label cumulative retraining
  (60,000 labels), on balanced accuracy over the 30 windows.
  * Margin: 0.01, one-sided Wilcoxon on dataset means of (triggered − full + 0.01).
  * Why 0.01 (set 2026-12-26, before any comparison): at 5% prevalence, a 0.01 drop in balanced accuracy is 2
    percentage points of recall at a fixed false-alarm rate (20 more missed attacks per 1,000), or 2 points of
    specificity at fixed recall. That is about the smallest loss a SOC would accept for a 24-fold cut in labels.
    It is also below the recall differences (0.96-0.99 vs 0.99-0.998) that notebook 35 found between budgeted
    and full-label policies, so the test is not trivially passed.
* **S2, fixed-schedule periodic (deployable comparator):** retrains at the end of every 6th window (windows 5,
  11, 17, 23, 29), 500 labels each, until the 2,500 budget is used.
  * The schedule is fixed by the design arithmetic (30 windows, 5 purchases), with no stream information and no
    pilot result.
  * It can spend more labels than the trigger. The labels used and the unused budget are reported next to the
    error.
* **S3, random-time retraining:** the same number of purchases as the trigger, at windows drawn uniformly
  (seeded). This tests whether informed timing adds value.
* **S4, memory:** accumulate all purchases vs keep the warm-up data plus only the newest purchase, both with
  triggered timing.
* **Reference (no test):** the frozen detector, which shows the benefit of any adaptation.
* **Sensitivity analyses** (pre-specified, exploratory):
  * **Unseen vectors:** every outcome is recomputed on evaluation rows whose exact feature vector does not occur
    in the stream's warm-up data. This matters most for CTU-13 (21% of novel-family rows were seen in warm-up),
    TON_IoT and 5G-NIDD.
  * **Lab level:** dataset means are averaged within each of the 5 labs, then tested with a Wilcoxon over the 5
    labs. The smallest one-sided p is 1/32, so this test can never reach 0.05, and it is reported as a direction
    check. Leave-one-lab-out medians are reported too.
  * Without the onset windows (the first window of each novel family); drift windows only.
  * Labels delayed by 1 and by 3 windows.
  * Attack prevalence of 2% and 10% (streams rebuilt by the notebook 42 code with only the prevalence changed).
  * UNSW with the TTL features restored.
  * 250 and 1,000 labels per retrain.
  * Cost ratios 1:1 and 100:1.

## 4. Operational outcomes (reported for every policy, dataset and stream)

| Metric | Purpose |
| --- | --- |
| Cost-weighted error (FN 10, FP 1; 1:1 and 100:1 as sensitivity) | Primary effectiveness |
| Labels consumed, and **unused budget** (2,500 − labels) | Annotation efficiency |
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
* **Attack-family allocation rule (applied in notebook 42):**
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

**Rule fixed before the audit was run (commit bef5c17; Sandesh kept it unchanged):**

* A family whose rows conflict with benign at a rate above 20% cannot take a seen or novel role.
* After that, a dataset stays primary only if:
  * at most 5% of its remaining attack rows conflict with benign, and
  * it still has 3 or more families with enough rows for 5 streams.
* A dataset that fails moves to the robustness set, and the power statement is redone for the smaller n.

Repeated vectors *within* a label are kept, because flood traffic repeats naturally, and their train/evaluation
overlap is reported. An exploratory rerun builds streams from vector-deduplicated attack rows.

## 7. Power and error rates (design/power_sim_42.py: the planned exact test, 8 datasets, 5 labs)

Model: stream difference = effect + lab effect + dataset effect + noise, with 5 streams per dataset and 20% exact
ties. The between-dataset share ρ is unknown, and one pilot dataset cannot estimate it, so ρ = 0.15-0.7 is
simulated. There are 100,000 runs for false-positive rates and 20,000 for power. Effects are in units of the SD of
a dataset mean (dz_dataset), and no "small/medium/large" labels are used.

**False-positive rates** (dz = 0), checked against Sandesh's independent 100,000-run simulation:

| ρ | One-sided | Two-sided, either direction |
| --- | --- | --- |
| 0.15 | 0.053 | 0.057 |
| 0.30 | 0.050 | 0.053 |
| 0.50 | 0.049 | 0.050 |
| 0.70 | 0.046 | 0.047 |

The shared lab effect pushes the error rate slightly above 5% when ρ is small. The paper reports this. Notebook
42's power cell counted only two-sided rejections with a positive mean, which understates the two-sided error
rate. Notebook 42 is left as run, and `power_sim_42.py` is the corrected calculation.

**Power** (ρ = 0.5; the range over ρ = 0.15-0.7 is in brackets):

| dz_dataset | One-sided | Two-sided, positive direction |
| --- | --- | --- |
| 0.5 | 0.30 (0.30-0.30) | 0.20 (0.20-0.20) |
| 0.8 | 0.57 (0.53-0.57) | 0.42 (0.40-0.42) |
| 1.0 | 0.72 (0.70-0.73) | 0.58 (0.56-0.59) |
| 1.2 | 0.85 (0.82-0.86) | 0.74 (0.70-0.75) |
| 1.5 | 0.96 (0.94-0.96) | 0.90 (0.87-0.90) |

The primary test reaches 80% power at a dataset-level effect of about 1.1-1.2 SD. It can reliably detect only
large, consistent advantages, and the paper says so. The pilot (notebook 43) is a **feasibility check only**: it is
not used to choose policies, settings or the sample size.

## 8. Notebook plan

* 42: label-conflict and overlap audit, stream indices with assertions (done).
* 43: feasibility pilot on the CIC-IoT-2023 flood subset (code paths, budgets, runtime).
* 44: trigger diagnostics on the CIC-IoT-2023 flood subset (`DIAG_44.md`; added after the pilot).
* 45: main experiment on the 40 primary streams, after `preregistration/PREREG_45.md` is committed.
* 46: robustness (CIC-IoT-2023 flood subset; the sensitivity analyses of section 3).
* 47: final statistical audit.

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
| 43 | – | feasibility pilot (CIC-IoT-2023), run 2026-12-27 |
| 44 | – | trigger diagnostics (`DIAG_44.md`), added after the pilot |
| 45 | 38 (planned) | main experiment, after `PREREG_45.md` |
| 46 | 39 (planned) | robustness |
| 47 | 40 (planned) | final statistical audit |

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
