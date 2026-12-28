"""Notebook 72 (Paper 2): "Attempted" flows as benign in the two CIC datasets. Written to design/PLAN_72.md.

Post hoc sensitivity analysis. The frozen code (`runner.py`, `triggers.py`, `main45.py`) is used unchanged. The only change is
one operation on the stream table (`relabel`): the family of every marked row becomes 'benign' before any label is used.

Four versions of every policy run:
- ORIGINAL       the labels of notebook 45 (compared with its saved record before anything else is done)
- SCORING        the predictions of ORIGINAL, scored with the new labels; nothing is trained
- NEW            new labels in warm-up, reference, calibration, purchases and scoring (the main version)
- OLD_WINDOWS    new labels, but the purchase windows of ORIGINAL; only for streams whose windows moved in NEW
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src.paper2 import main45 as M, main71 as F, runner
from src.paper2.runner import FN_COST, FP_COST, assemble, run_stream
from src.paper2.triggers import fill, warmup_medians

DATASETS = ('cicids2017', 'cse_cic_ids2018')
POLICIES = ['frozen', 'triggered', 'periodic', 'periodic_fixed']
ORIGINAL, SCORING, NEW, OLD_WINDOWS = 'original labels', 'new scoring only', 'new labels', 'new labels, old windows'
PARTS = {'windows 0-9': range(0, 10), 'windows 10-19': range(10, 20), 'windows 20-29': range(20, 30), 'all': range(30)}
COUNTS = ('tp', 'fp', 'fn', 'tn')
BUDGET, PER_PURCHASE = 2_500, 500

_spec = importlib.util.spec_from_file_location('attempted_count', Path(__file__).resolve().parents[2] / 'audit' / '71_attempted_count.py')
COUNT = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(COUNT)      # follows rows back to the mark, draws purchases again


class Stop(RuntimeError):
    """A condition of the plan under which the notebook must stop."""


def need(ok, text):
    if not ok:
        raise Stop(text)


# ---------------------------------------------------------------- the change of label
def relabel(S, mark):
    """The stream table with every marked row as benign. Rows, order and windows stay. mark: one value per row of the cleaned file."""
    m = np.asarray(mark, bool)[S.row.to_numpy()]
    need(not (m & (S.family.to_numpy() == 'benign')).any(), 'a benign row carries the mark')
    out = S.copy(); out['family'] = np.where(m, 'benign', S.family.to_numpy())
    if 'attack' in out:
        out['attack'] = out.family.to_numpy() != 'benign'
    return out


def marks_of(S, mark, s):
    """Marks of the warm-up rows and of the rows of each window, in the order of `runner.assemble`."""
    x = S[S.stream == s]; mark = np.asarray(mark, bool)
    return mark[x[x.segment == 'warmup'].row.to_numpy()], [mark[x[x.window == t].row.to_numpy()] for t in range(M.N_WIN)]


# ---------------------------------------------------------------- policy runs with their predictions
@contextlib.contextmanager
def keep_predictions():
    """While active, every policy run of the frozen code also returns the prediction of each row, the range of counts that borderline
    rows allow (rule of notebooks 49 and 71) and a hash of the rows behind each model it trained. No value is changed."""
    probs, fits, keep = [], [], (runner.Detector, runner.run_policy)
    class Watched(runner.Detector):
        def __init__(self, X, y, *a, **k):
            super().__init__(X, y, *a, **k); original = self.rf.predict_proba
            fits.append(hashlib.sha256(np.ascontiguousarray(X, dtype=np.float32).tobytes()).hexdigest())
            def predict_proba(Z):                      # RandomForestClassifier.predict takes its class from this very array
                p = original(Z); probs.append(np.array(p)); return p
            self.rf.predict_proba = predict_proba
    def run_policy(policy, Xw, yw, *a, **k):
        probs.clear(); fits.clear(); r = keep[1](policy, Xw, yw, *a, **k); masks = k.get('masks')
        assert len(probs) == len(yw), 'not one prediction per window'
        r['pred'] = [p[:, 1] > p[:, 0] for p in probs]; r['trained_on'] = list(fits)
        for t, (w, p) in enumerate(zip(r['per_window'], probs)):
            y = np.asarray(yw[t]); w.update(F.feasible(p, y)); assert counts(r['pred'][t], y) == {c: w[c] for c in COUNTS}, 'kept predictions differ from the counts'
            if masks is not None:
                m = np.asarray(masks[t], bool); w.update({f'{n}_u': v for n, v in F.feasible(p[m], y[m]).items()})
        return r
    runner.Detector, runner.run_policy = Watched, run_policy
    try:
        yield
    finally:
        runner.Detector, runner.run_policy = keep


def counts(pred, y):
    a = np.asarray(y) == 1; p = np.asarray(pred, bool)
    return dict(tp=int((p & a).sum()), fp=int((p & ~a).sum()), fn=int((~p & a).sum()), tn=int((~p & ~a).sum()))


def total(c):
    return FN_COST * c['fn'] + FP_COST * c['fp']


def run_labels(S, X, H, s, *, seed, rf_kw=None):
    """The four T1 policies on one stream with the labels of S, by the frozen code (`assemble` reads the labels from S only)."""
    A = assemble(S, X, None, s, row_hash=H)
    with keep_predictions():
        runs, cal, seconds = run_stream(A, trigger='T1', prevalence=0.05, seed=seed, per_retrain=PER_PURCHASE, budget=BUDGET, policies=POLICIES, rf_kw=rf_kw)
    tr = runs['triggered']; bought = [w['window'] for w in tr['per_window'] if w['labels']]
    need(runs['periodic']['labels'] == tr['labels'] == PER_PURCHASE * len(bought), f'stream {s}: the matched pair bought different numbers of labels')
    trig = dict(tau=cal['tau_eff'], tau_disjoint=cal['tau_disjoint'], tau_perm=cal['tau_perm'], fires=list(tr['fires']), purchases=bought, scores=[w['score'] for w in tr['per_window']])
    return dict(stream=s, runs={p: runs[p] for p in POLICIES}, trig=trig, y=[np.asarray(y) for y in A['yw']], unseen_share=float(np.mean(np.concatenate(A['unseen']))), seconds=seconds)


def run_old_windows(S, X, H, s, original, *, seed, rf_kw=None):
    """The labels of S with the purchase windows of `original`, for the matched pair. The purchased rows must be the same as there."""
    A = assemble(S, X, None, s, row_hash=H); med = warmup_medians(A['warm_X']); warm = fill(A['warm_X'], med); Xw = [fill(x, med) for x in A['Xw']]; out = {}
    with keep_predictions():
        det0 = runner.Detector(warm, A['warm_y'], rf_kw, med=med)
        for p in ('triggered', 'periodic'):
            r = runner.run_policy('periodic', Xw, A['yw'], det0, warm, A['warm_y'], med=med, retrain_at=original['runs'][p]['retrain_windows'],
                                  per_retrain=PER_PURCHASE, budget=BUDGET, seed=seed, rf_kw=rf_kw, masks=A['unseen'])
            need(r['trained_on'] == original['runs'][p]['trained_on'] and r['labels'] == original['runs'][p]['labels'], f'stream {s}, {p}: the old windows did not buy the old rows')
            out[p] = r
    return dict(stream=s, runs=out, y=[np.asarray(y) for y in A['yw']])


# ---------------------------------------------------------------- checks
def compare_with_45(new, old):
    """Step 2 of the plan: rows of the comparison with the saved record of notebook 45, by the functions of notebook 71."""
    names = [f'T1:{p}' for p in POLICIES]
    a = dict(stream=new['stream'], policies={f'T1:{p}': M._policy_record(r, BUDGET) for p, r in new['runs'].items()}, trig={'T1': new['trig']}, score_fixed={}, control={}, unseen_share=new['unseen_share'])
    b = dict(old, policies={p: old['policies'][p] for p in names}, trig={'T1': old['trig']['T1']}, score_fixed={}, control={})
    return F.compare_stream(a, {f'T1:{p}': r['per_window'] for p, r in new['runs'].items()}, b)


def rescore(original, marks, y_new):
    """Step 3: the kept predictions against the new labels, window by window, with the exact identity as a check.
    M marked rows, A of them alerted: FP + A, FN - (M - A), error total + 11 A - 10 M. Returns {policy: [counts]}."""
    out = {}
    for p, r in original['runs'].items():
        out[p] = []
        for t, pred in enumerate(r['pred']):
            m = marks[t]; need((np.asarray(y_new[t]) == (original['y'][t] * ~m)).all(), f'window {t}: the new labels are not the old ones without the marked rows')
            c, o = counts(pred, y_new[t]), {k: r['per_window'][t][k] for k in COUNTS}; n, a = int(m.sum()), int((pred & m).sum())
            need(c['fp'] - o['fp'] == a and o['fn'] - c['fn'] == n - a and total(c) - total(o) == 11 * a - 10 * n, f'{p}, window {t}: the scoring identity does not hold')
            out[p].append(c)
    return out


def purchase_mix(S, mark, s, windows, seed):
    """Labels, attack labels (original meaning) and marked rows of the purchases at these windows, drawn again with the frozen seeds."""
    x = S[S.stream == s]; rows = [x[x.window == t].iloc[i] for t, i in COUNT.purchased_positions(windows, seed)]
    b = pd.concat(rows) if rows else x.iloc[:0]; a = int((b.family != 'benign').sum()); m = int(np.asarray(mark, bool)[b.row.to_numpy()].sum())
    return dict(purchases=len(rows), labels=len(b), attack_labels_original=a, marked=m, attack_labels_new=a - m)


def check_unmoved(original, scored, new, warm_marks, marks, mixes):
    """What must stay the same with the new labels. Returns rows (check, ok); section 3 and step 5 of the plan."""
    rows = []; same_trigger = all(F.same(original['trig'][k], new['trig'][k]) for k in original['trig'])
    if not warm_marks.any():
        rows.append(dict(check='no marked warm-up row: threshold, scores, alarms and purchases identical', ok=same_trigger))
    for p in POLICIES:                                 # no marked row in the training data and the same windows: the same models
        o, n = original['runs'][p], new['runs'][p]
        if not warm_marks.any() and mixes[p]['marked'] == 0:
            ok = o['retrain_windows'] == n['retrain_windows'] and o['trained_on'] == n['trained_on']
            ok &= all(w[f'{k}_min'] <= c[k] <= w[f'{k}_max'] for w, c in zip(n['per_window'], scored[p]) for k in ('fn', 'fp'))
            rows.append(dict(check=f'{p}: no marked training row, counts as with new scoring only', ok=bool(ok)))
    if not warm_marks.any() and not any(m.any() for m in marks):
        ok = same_trigger and all(w[f'{k}_min'] <= v[k] <= w[f'{k}_max'] for p in POLICIES for w, v in zip(new['runs'][p]['per_window'], original['runs'][p]['per_window']) for k in ('fn', 'fp'))
        rows.append(dict(check='stream without any marked row: the original result is repeated', ok=bool(ok)))
    return rows


# ---------------------------------------------------------------- tables (counts only)
def window_rows(ds, s, version, policy, per_window, preds, marks):
    out = []
    for t, (w, pred) in enumerate(zip(per_window, preds)):
        c = {k: int(w[k]) for k in COUNTS}; n = sum(c.values())
        out.append(dict(dataset=ds, stream=s, version=version, policy=policy, window=t, rows=n, attack_rows=c['tp'] + c['fn'], attack_percent=100 * (c['tp'] + c['fn']) / n,
                        marked_rows=int(marks[t].sum()), marked_alerted=int((pred & marks[t]).sum()), **c, error_total=total(c)))
    return out


def stream_tables(ds, x, marks):
    """All window rows of one stream. x: dict(original, scored, new, old_windows or None)."""
    out = []
    for p in POLICIES:
        o, n = x['original']['runs'][p], x['new']['runs'][p]
        out += window_rows(ds, x['stream'], ORIGINAL, p, o['per_window'], o['pred'], marks) + window_rows(ds, x['stream'], SCORING, p, x['scored'][p], o['pred'], marks) + window_rows(ds, x['stream'], NEW, p, n['per_window'], n['pred'], marks)
        if x['old_windows'] and p in x['old_windows']['runs']:
            r = x['old_windows']['runs'][p]; out += window_rows(ds, x['stream'], OLD_WINDOWS, p, r['per_window'], r['pred'], marks)
    return out


def part_table(W):
    """Totals of the parts of each stream. Recall comes from the summed counts and is empty if no attack is left."""
    out = []; ids = ['dataset', 'stream', 'version', 'policy']; add = ['rows', 'attack_rows', 'marked_rows', 'marked_alerted', *COUNTS, 'error_total']
    for part, sel in PARTS.items():
        g = W[W.window.isin(sel)].groupby(ids, sort=False)[add].sum().reset_index(); out.append(g.assign(part=part))
    T = pd.concat(out, ignore_index=True)
    T['attack_percent'] = 100 * T.attack_rows / T.rows; T['recall'] = T.tp / T.attack_rows.where(T.attack_rows > 0); T['error'] = T.error_total / T.rows
    return T[ids + ['part', 'rows', 'attack_rows', 'attack_percent', 'tp', 'fn', 'recall', 'fp', 'tn', 'error_total', 'error', 'marked_rows', 'marked_alerted']]


def pair_table(P):
    """Matched periodic minus T1 per stream (error totals; positive: the trigger was better). P: output of part_table."""
    a = P[P.part == 'all'].pivot(index=['dataset', 'stream', 'version'], columns='policy', values='error_total').reset_index()
    n = P[P.part == 'all'].groupby(['dataset', 'stream', 'version']).rows.first().reset_index()
    a = a.merge(n, on=['dataset', 'stream', 'version']); d = a.periodic - a.triggered
    return pd.DataFrame(dict(dataset=a.dataset, stream=a.stream, version=a.version, periodic_total=a.periodic.astype('int64'), triggered_total=a.triggered.astype('int64'), rows=a.rows,
                             difference_total=d.astype('int64'), difference=d / a.rows, relative_percent=100 * d / a.periodic.where(a.periodic > 0)))


def dataset_table(T):
    """The five streams of a dataset together, as in notebook 45. Versions that do not cover all five streams are left out."""
    out = []
    for (ds, v), g in T.groupby(['dataset', 'version'], sort=False):
        if len(g) == M.N_STREAMS:
            d = int(g.difference_total.sum()); out.append(dict(dataset=ds, version=v, periodic_total=int(g.periodic_total.sum()), triggered_total=int(g.triggered_total.sum()), difference_total=d, difference=d / int(g.rows.sum()),
                            relative_percent=100 * d / g.periodic_total.sum() if g.periodic_total.sum() else np.nan, streams_trigger_better=int((g.difference_total > 0).sum()), streams_equal=int((g.difference_total == 0).sum()), streams_trigger_worse=int((g.difference_total < 0).sum())))
    return pd.DataFrame(out)


def descriptive_h1(saved, T, version):
    """H1 by the rules of PREREG_45 sections 3 and 3a with the two CIC datasets of `version` and the six saved ones. Descriptive, post hoc.
    saved: 45_per_stream_policy.csv. All values are given whatever the direction."""
    R = {}
    for ds, *_ in M.PRIMARY:
        g = saved[saved.dataset == ds]; R[ds] = []
        for s in range(M.N_STREAMS):
            if ds in DATASETS:
                r = T[(T.dataset == ds) & (T.stream == s) & (T.version == version)]; assert len(r) == 1; v = {'T1:periodic': int(r.periodic_total.iloc[0]), 'T1:triggered': int(r.triggered_total.iloc[0])}
            else:
                v = {p: int(g[(g.stream == s) & (g.policy == p)].all_num.item()) for p in ('T1:periodic', 'T1:triggered')}
            R[ds].append(dict(stream=s, policies={p: dict(all_num=n, all_n=M.FLOWS_STREAM) for p, n in v.items()}))
    d = M.dataset_diffs(R, 'T1:periodic', 'T1:triggered'); return h1_summary(d, M.dataset_mean_cost(R, 'T1:periodic')) | dict(version=version), d


def h1_summary(d, base=None):
    h = M.test_row('H1 periodic(T1) - triggered(T1)', d, 'greater', note='descriptive, post hoc; notebook 45 stays primary'); v = list(d.values())
    out = dict(status='descriptive, post hoc', median=h['median'], trigger_better=sum(x > 0 for x in v), equal=sum(x == 0 for x in v), trigger_worse=sum(x < 0 for x in v), p_one_sided_benefit=h['p'], p_two_sided=h['p_two_sided'],
               hodges_lehmann=h['hl'], ci_low=h['ci_low'], ci_high=h['ci_high'], harm_rule_met=bool(h['p_two_sided'] < 0.05 and h['median'] < 0 and h['ci_high'] < 0))
    if base is not None:
        out['median_relative_reduction_percent'] = 100 * float(np.median(list(M.practical(d, base).values())))
    return out
