# Notebook 47: why the trigger stayed inactive (plan, committed before the run)

Written 2026-12-28. **Exploratory. Designed after the results of notebooks 45 and 46 were seen**, from Sandesh's five
questions of 2026-12-28. It was not pre-registered in PREREG_45, changes no result or verdict there, and proposes no
new trigger. It contains no hypothesis test and gives no p-value: every number is descriptive, and the paper must label
it so.

Known before this plan was written: T1 bought no labels in 28 of 40 streams; the same 25 of 37 matched streams bought
none at 2%, 5% and 10%; 15 of T1's 16 detections also occur in the matched controls; one of the 28 streams fired once but
too late to buy. The per-window scores of the inactive streams had not been examined for these questions.

## 1. Data and what is computed

* **No model is trained.** Saved results are used wherever they are enough: T1 thresholds, fires, scores and the frozen
  model's recall from the notebook 45 checkpoints, thresholds and fires at 2% and 10% from the notebook 46 checkpoints.
* Per-feature KS values were not saved, so they are recomputed from the notebook 42 streams, with the frozen
  `triggers.py`: each window against the warm-up benign rows, for the real stream, its matched control (same benign
  rows; novel-family rows replaced by unused seen-family rows, PREREG_45 section 5a) and, at 5%, the window's benign rows
  alone.
* **Reproduction check, every stream.** The replayed T1 scores must equal notebook 45's within 1e-9 and the fires must be
  identical, for the real stream and the control; at 2% and 10% the fires must equal notebook 46's. Otherwise the
  notebook stops.
* The unit shown is the stream or the event (40 streams, 80 events: family A at window 10, B at 20, ten windows each),
  always with counts per dataset, because streams of one dataset are not independent.
* T1 only. All thresholds other than T1's own are **diagnostic counterfactuals**. None is a proposal, none is linked to
  retraining cost, and the locked trigger roles do not change.

## 2. Questions, measures and fixed readings

"Inactive" = bought no labels. "Exceeds" = T1 score above T1's threshold tau. "Quiet" = windows 0-9.

### Q1 and Q3. Threshold too high, or score too low? (28 inactive streams; the 25 always-inactive ones marked)

Each inactive stream gets the first category that applies, once for the real stream and once for its control:

| Category | Rule |
|---|---|
| late | the trigger fired, but only after the last useful window (28) |
| persistence | at least one window from 10 on exceeds tau, but the trigger never fired |
| threshold | no window from 10 on exceeds tau, but two windows in a row within one event exceed the stream's own highest quiet score |
| score | none of these: the score never rises clearly above the stream's own quiet level |

"Threshold" uses the stream's own quiet windows, which the deployed trigger does not know, so it shows what a perfectly
placed threshold could have caught. If the control falls in the same category, the rise is not specific to the new
family, and the reading must say so.

### Q3 continued. Could the new family have moved the score enough at all?

* In a drift window, the real and control windows have the same benign rows and differ only in the 100 attack rows. So
  score_real ≤ score_control + ceiling, where ceiling = mean over features of KS(real window, control window) =
  0.05 × the mean per-feature KS between the novel rows and the seen-family rows. This is a mathematical bound.
* Gap = tau − score_control. If ceiling < gap, the window is **out of reach**: replacing the seen family by the new one
  could not have raised the score to tau. Reported per event: windows out of reach (of 10), median gap, median ceiling
  and the change that occurred (score_real − score_control).
* Reading: an event is out of reach if at least 9 of its 10 windows are, so two in a row cannot exceed because of the
  family. If most events of the inactive streams are out of reach, the limit is what a mean over all features can show at
  this prevalence. If most are within reach but did not exceed, it is the size or direction of the change that occurred.

### Q2. Why the same 25 streams are inactive at 2%, 5% and 10%

* Per stream and level: tau, median quiet score, median drift score, highest drift score, and headroom = tau − highest
  drift score.
* From 2% to 10%, the change in tau and the change in the median drift score. Reading per stream: "threshold kept pace"
  if tau rises by at least as much as the median drift score, otherwise "score gained on the threshold". No reading is
  based on the matched controls here, since they exist only at 5%.

### Q4. Did the two-window rule block useful alarms? Both sides are reported

* T1 is replayed at the same tau with persistence 1 instead of 2, on the real stream and on the control.
* **Blocked:** events detected with persistence 1 but not 2, split into real only (specific to the new family) and also
  in the control at the same event.
* **Prevented:** false alarms the rule removes, namely extra fires in quiet windows (per 100) and extra events "detected"
  in the controls, where no new family exists.
* Reading: the rule suppressed useful alarms only to the extent that the real-only events gained exceed the control-only
  events gained. If both rise together, persistence 1 only makes the trigger fire more often.
* The same counts at tau × 0.9, 0.8, 0.7, 0.6 and 0.5, each with persistence 1 and 2, show whether any lower threshold
  separates real from control. No setting will be selected from this table.

### Q5. Did the classifier degrade without detectable marginal drift? (80 events)

* **Degraded event:** the frozen model's recall is below 0.8 (PREREG_45 section 5a rule) in at least 5 of the event's 10
  windows.
* **Single-feature signal:** for one feature, KS in two windows in a row of the event is above that feature's own highest
  quiet value in the real stream, and in neither window in the control. Many features are examined, so this happens by
  chance; the benchmark is the same count with real and control swapped.
* **Marginal signal present:** more features signal in the real stream than in the swapped count. Otherwise absent.
* Table: degraded or not × T1 detected or not × marginal signal present or absent.
* Reading: degraded, signal present, T1 silent = the change is visible in single features but lost in T1's average.
  Degraded, signal absent = degradation without marginal drift that these KS values can show. This does not rule out
  joint (multivariate) drift, which notebook 48 is meant to examine.

### Active streams, for comparison

For the 12 active streams: the share of the rise in median score from quiet to drift windows that the control shows too.
A share near 1 means that benign traffic change, not the new family, moved the score.

## 3. Limits stated in advance

* The controls exist because the experiment knows the labels. These are explanations, not something a deployed trigger
  could compute.
* The conclusions concern a mean-KS trigger with these calibrations, at 2-10% prevalence, on these streams.
* Categories depend on cut-offs fixed here (two windows in a row, 9 of 10, 5 of 10, recall 0.8). They are conventions.

## 4. Outputs and run time

* `results/47/`: `47_inactive_streams.csv`, `47_events.csv`, `47_windows.csv`, `47_prevalence.csv`,
  `47_persistence_threshold.csv`, `47_active_streams.csv`, `47_meta.json`; one checkpoint per stream, so the notebook
  resumes.
* No model training. Run time is estimated at hand-over from tests on synthetic data.
