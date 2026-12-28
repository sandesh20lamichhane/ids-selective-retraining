# Notebook 47: why the trigger stayed inactive (exploratory results)

Run by Sandesh in Colab on 2026-12-28 (01:33-02:03 UTC). Code dd75a76; plan and fixed readings `design/PLAN_47.md`.
**Exploratory and diagnostic: designed after the notebook 45 and 46 results were seen.** No hypothesis test, no p-value,
no new trigger, and no threshold, persistence or summary is selected. Everything concerns T1 (mean per-feature KS) with
its calibration, at 2-10% prevalence, on these streams. No model was retrained.

## Completeness and match checks

* 40 of 40 streams at 5% and 74 of 74 prevalence replays (37 streams at 2% and 10%); no failed cell, no missing value.
* Every stream reproduced notebook 45 (recalibrated threshold, scores, fires, purchases, control fires; largest score
  difference 0) and every prevalence replay reproduced notebook 46 (threshold, fires, purchases).
* Independent recheck, `audit/47_recheck.py` (imports nothing from `src/`): 20 of 20 checks pass, including the
  per-feature tables and all replays recomputed from the 40 raw stream files.
  Not rechecked independently: the KS values themselves, which rest on the match with notebooks 45 and 46.

## 1. Threshold sensitivity (28 inactive streams)

* The highest drift-window score was a median 0.59 of the threshold (range 0.13-1.88). It reached 90% of the threshold
  in 3 streams and stayed below half in 12. No quiet window exceeded it.
* Categories (rules in the plan): threshold 18, score 8, persistence 1, late 1. Of the 25 streams inactive at 2%, 5% and
  10%: threshold 17, score 7, persistence 1.
* "Threshold" means that the score rose above the stream's own quiet maximum but never reached tau. In 17 of these 18
  streams the matched control, which has no new family, falls in the same category. The rise is therefore not specific
  to the new family.

## 2. Added check: could the new family have moved the score to the threshold?

* In 53 of the 56 events of inactive streams, no: exchanging seen-family rows for new-family rows could not have raised
  the score to tau in at least 9 of the 10 windows (all 10 windows in 52 events, 9 in one: CTU-13 stream 1, B). Over
  single windows: 545 of 560. This is a mathematical bound, not an estimate.
* Of these 56 events, 55 had no alarm. One had an alarm in window 29, too late to buy (TON_IoT stream 2, B).
* Median gap to the threshold 0.084; median largest possible rise 0.017; median change that occurred −0.0004.
* The other three events, where the bound does not settle it: CSE-CIC-IDS2018 stream 4 (B) and Kitsune stream 2 (A), no
  alarm; TON_IoT stream 2 (B), the late alarm.
* The bound concerns the exchange of families only. A change in the benign traffic can still move the score.

## 3. Persistence (all 80 events, T1's own threshold)

| Rule | Detected in real | Detected in control | Missed | First alarm while recall < 0.8 | Quiet alarms per 100 windows |
|---|---|---|---|---|---|
| 2 windows (T1) | 16 | 15 | 64 | 15 | 1.00 |
| 1 window | 18 | 18 | 62 | 16 | 1.25 |

* The two extra events are also detected in the control. By the plan's rule there is no evidence that the two-window rule
  suppressed family-specific alarms. The threshold was calibrated on single windows, so the rules are not equally strict.
* Lower thresholds, full replays: at half of tau with 2 windows, 37 events are detected in real and 33 in the control, with
  6.75 quiet alarms per 100 windows. At every setting real and control stay within 4 events of each other. No setting separates new
  families from the control clearly, and none is selected.

## 4. Prevalence (the 25 streams inactive at every level)

* Highest drift score / threshold, median: 0.557, 0.559 and 0.563 at 2%, 5% and 10%.
* From 2% to 10% the median drift score rose by 0.010 and the threshold by 0.004 (medians over streams). The score gained
  on the threshold in 18 streams; the threshold kept pace in 7. The gain is small against a median headroom of 0.075 at 10%.
* So more prevalence was not enough under this calibration. This does not establish the cause.

## 5. Missed adaptation (all 40 streams)

* 41 degraded episodes (frozen recall below 0.8), 530 windows. T1 bought no labels at or after 413 of them (78%).
* 29 episodes, in 26 streams, were unanswered. 23 are in inactive streams (22 of the 28 streams, 323 windows).
* The 12 answered episodes waited a median 7.5 windows for the first purchase.
* CSE-CIC-IDS2018: all 100 drift windows degraded, no purchase. These are missed chances to adapt, not proof that
  adapting would have helped.

Degraded events (recall below 0.8 in at least 5 of 10 windows): 52 of 80. T1 detected 15 of them and missed 37.

## 6. Feature dilution

| Summary (56 events of inactive streams) | Real and control | Real only | Control only | Net |
|---|---|---|---|---|
| Mean (T1) | 28 | 2 | 3 | −1 |
| Top-k | 24 | 3 | 2 | +1 |
| Maximum | 21 | 6 | 3 | +3 |

* The plan's rule is met ("dilution supported"), but **weakly**: the difference is a few events of 56, and the six real-only
  events of the maximum come from four streams in three datasets (Kitsune, UNSW-NB15, CSE-CIC-IDS2018). Most rises are in the control too.
* Single features: in 21 of the 32 degraded events of inactive streams, more features signal in the real stream than in the
  swapped count; the opposite holds in 7 and 4 are ties. Ten of the 21 are CSE-CIC-IDS2018 (10 of 10 events). In the other
  datasets it is 11 against 7, out of 22.
* So marginal change specific to the new family is visible in single features in CSE-CIC-IDS2018 and lost in the average;
  elsewhere the evidence is mixed. In the other 11 degraded events there was no such marginal signal. That does not rule
  out joint drift.
* These summaries use each stream's own quiet windows and are not deployable triggers.

## Active streams

In 10 of the 12 active streams the score rose in the drift windows; the matched control shows a median 99% of that rise
(range 55-107%). In the other two the median score did not rise. Most of the rise thus also appears without a new
family. The controls keep known attacks as well as benign traffic, so they do not show that benign change alone caused the alarms.

## What the paper may say (exploratory)

At 2-10% prevalence, a score averaged over all features against T1's calibrated threshold leaves almost no
room for a new attack family to trigger it. Waiting for two windows was not the main obstacle, and lower thresholds raise
alarms about equally without a new family. Not shown: that another detector would do better, that adapting would have
reduced cost, or the cause of inactivity in any single stream.

## Exploratory addition: fixed periodic retraining in the 28 inactive streams (found by Sandesh, 2026-12-28)

From the saved notebook 45 results, recomputed: `47_exploratory_inactive_vs_fixed.csv`. Not in any plan.

* Fixed periodic retraining had lower weighted error in **28 of 28** inactive streams; median relative reduction **73.47%**
  (range 1.1% to 94.9%; CTU-13 smallest, stream median 4.3%).
* **Labels differ: fixed periodic bought 2,500 per stream, T1 bought 0.** T1 equals the frozen model in these streams, so this compares
  five retrains with none.
* It shows that useful adaptation was possible there at a larger label cost. It does not show that periodic timing caused
  the gain, nor how much fewer labels would achieve. The 28 streams come from 8 datasets and are not independent.
* It adds to the statements above that adapting was not shown to help: with 2,500 labels on a fixed schedule it did, in these
  streams. Whether adapting at T1's missed windows would have helped is still not shown.

## Corrections (2026-12-28, after Sandesh's review; no number was recomputed differently)

* Section 2 separates events with no alarm (55) from the one late alarm, and 10 of 10 windows (52 events) from 9 of 10 (1 event).
  The earlier text called the late alarm "not detected". All 56 events come from streams selected because T1 bought nothing.
* The active-streams paragraph no longer says that benign change was mostly what T1 reacted to; the controls cannot show that.
* "No evidence that ..." statements here are descriptive and do not show equivalence.
