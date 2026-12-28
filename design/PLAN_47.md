# Notebook 47: why the trigger stayed inactive (plan, committed before the run)

Written 2026-12-28. **Exploratory. Designed after the results of notebooks 45 and 46 were seen**, from Sandesh's five
questions of 2026-12-28. It was not pre-registered in PREREG_45, changes no result or verdict there, and proposes no
new trigger. It contains no hypothesis test and gives no p-value: every number is descriptive, and the paper must label
it so.

Known before this plan was written: T1 bought no labels in 28 of 40 streams; the same 25 of 37 matched streams bought
none at 2%, 5% and 10%; 15 of T1's 16 detections also occur in the matched controls; one of the 28 streams fired once but
too late to buy. The per-window scores of the inactive streams had not been examined for these questions.

**Revision 1 (2026-12-28, before any run and before any notebook 47 number was seen).** The first version was committed
as cc3f7b3. Sandesh then asked for five measurements: threshold sensitivity, persistence, prevalence, missed adaptation
and feature dilution. This version adds what was missing (score-to-threshold ratios and exceedance counts, Q6 missed
adaptation, Q7 feature dilution, recalibration of the thresholds as a check), and replaces "useful alarm" with "alarm
during degradation".

**What the wording means.** An alarm during degradation is an alarm raised in a window where the frozen model's recall is
below 0.8. It is only *potentially* useful: showing that it improves performance needs a retraining run, and this
notebook runs none. Streams that stay inactive from 2% to 10% show that more prevalence was not enough under the tested
calibration; they do not show the cause.

## 1. Data and what is computed

* **No model is trained.** Saved results are used wherever they are enough: T1 thresholds, fires, scores and the frozen
  model's recall from the notebook 45 checkpoints, thresholds and fires at 2% and 10% from the notebook 46 checkpoints.
* Per-feature KS values were not saved, so they are recomputed from the notebook 42 streams, with the frozen
  `triggers.py`: each window against the warm-up benign rows, for the real stream, its matched control (same benign
  rows; novel-family rows replaced by unused seen-family rows, PREREG_45 section 5a) and, at 5%, the window's benign rows
  alone.
* Notebook 46 saved thresholds, fires and purchases at 2% and 10% but not the per-window scores, so those scores are
  recomputed too.
* **Reproduction check, every stream, before its numbers are used.** At 5%: recalibrated threshold and replayed scores
  equal to notebook 45's within 1e-9, fires and purchases identical, control fires identical. At 2% and 10%: recalibrated
  threshold equal to notebook 46's within 1e-9, fires and purchases identical. Otherwise the notebook stops.
* **Every counterfactual setting is a full replay of the trigger**, because each fire moves the reference to the window
  just seen. Counting isolated exceedances would give a wrong answer.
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
placed threshold could have caught. For every inactive stream the table also gives tau, the highest quiet and drift
scores, the ratio of the highest drift score to tau, and the number of quiet and drift windows above tau. If the control falls in the same category, the rise is not specific to the new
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

* Per stream and level, for the same 37 streams: tau (recalibrated at each level), median quiet score, median drift score,
  highest drift score, its ratio to tau, windows above tau, and headroom = tau − highest drift score.
* From 2% to 10%, the change in tau and the change in the median drift score. Reading per stream: "threshold kept pace"
  if tau rises by at least as much as the median drift score, otherwise "score gained on the threshold". No reading is
  based on the matched controls here, since they exist only at 5%.

### Q4. What did the two-window rule block, and what did it prevent?

* T1 is replayed at the same tau with persistence 1 instead of 2, on the real stream and on the control.
* **The two rules do not have matched false-alarm rates.** `triggers.calibrate` sets tau from single-window scores (the
  larger of the highest disjoint calibration window and the 0.999 quantile of 200 random ones). It does not take the
  two-window rule into account; that rule is an extra protection on top. So persistence 1 must fire at least as readily,
  and the comparison is not one of two equally strict rules.
* For each rule: events detected and missed (of 80), events whose first alarm comes in a degraded window (alarm during
  degradation), alarms in quiet windows per 100, and events "detected" in the controls, where no new family exists.
* **Blocked:** events detected with persistence 1 but not 2, split into real only (specific to the new family) and also in
  the control. **Prevented:** the extra quiet fires and the extra control events.
* Reading: the rule suppressed family-specific alarms only if the real-only events gained exceed the control-only events
  gained. If both rise together, persistence 1 only makes the trigger fire more often.
* The same counts at tau × 0.9, 0.8, 0.7, 0.6 and 0.5, each with persistence 1 and 2, show whether any lower threshold
  separates real from control. **No threshold or rule will be selected from this table.**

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

### Q6. Missed adaptation (all 40 streams, 5% prevalence)

* A **degraded episode** is a run of consecutive windows with frozen recall below 0.8. It is **unanswered** if T1 bought no
  labels from its first window to window 28.
* Reported: number and length of episodes, answered or not, delay to the first purchase, and the number of degraded windows
  with no purchase at or after them, per stream and dataset, for inactive and active streams.
* Degradation is that of the frozen model. In an inactive stream that is the deployed model; in an active stream the
  model changes after a purchase, so there it only marks when help was first needed.
* An unanswered episode is a missed chance to adapt, not proof that adapting would have helped.

### Q7. Feature dilution (events of the inactive streams; all 80 events also shown)

* Three summaries of the same per-feature KS values against the warm-up reference: mean (T1), top-k (T2's k) and
  maximum. All three are treated alike: an event "rises" if two windows in a row exceed that summary's own highest quiet
  value in that stream.
* Reported for each summary: events that rise in real only, in control only, in both; the median ratio of the event's
  highest value to the quiet maximum; the median real − control difference.
* Reading: dilution is supported if top-k or the maximum has a larger real-only minus control-only count than the mean.
  Otherwise, focusing on the most shifted features does not make these events more visible.
* These use each stream's own quiet windows and are not deployable triggers.

### Active streams, for comparison

For the 12 active streams: the share of the rise in median score from quiet to drift windows that the control shows too.
A share near 1 means that benign traffic change, not the new family, moved the score.

## 3. Limits stated in advance

* Diagnostic only. No winning threshold, persistence or summary is chosen from these results.

* The controls exist because the experiment knows the labels. These are explanations, not something a deployed trigger
  could compute.
* The conclusions concern a mean-KS trigger with these calibrations, at 2-10% prevalence, on these streams.
* Categories depend on cut-offs fixed here (two windows in a row, 9 of 10, 5 of 10, recall 0.8). They are conventions.

## 4. Outputs and run time

* `results/47/`: `47_inactive_streams.csv`, `47_events.csv`, `47_windows.csv`, `47_prevalence.csv`,
  `47_persistence_threshold.csv`, `47_episodes.csv`, `47_dilution.csv`, `47_active_streams.csv`, `47_meta.json`; one checkpoint per stream, so the notebook
  resumes.
* No model training. On synthetic data (10-17 features) the 40 streams and 74 prevalence replays took 9 minutes. The cost
  grows with the number of features (19-145 in the real data), so about 1 to 1.5 hours is expected.
