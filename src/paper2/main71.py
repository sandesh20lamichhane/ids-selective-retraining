"""Notebook 71 (Paper 2): the checks of the final audit that need the datasets. Written to design/PLAN_71.md, section 3.

Nothing here is a new experiment. Notebook 45 is repeated with its own frozen code (`main45.run_one_stream`) and its own seeds.
The frozen code returns only totals, so `watch` keeps a copy of the counts of every window as they pass through. It replaces
functions in memory while a stream runs and puts them back afterwards. It edits no file and changes no value.
"""
from __future__ import annotations

import contextlib
import re
import time

import numpy as np
import pandas as pd

from src.paper2 import main45 as M, runner
from src.paper2.main49 import BORDER, PARTS, saved_counts
from src.paper2.runner import FN_COST, FP_COST, N_QUIET, assemble
from src.paper2.triggers import fill, warmup_medians

POLICIES = [f'T1:{p}' for p in M.T1_POLICIES] + ['T2:triggered', 'T2:periodic', 'T0:triggered', 'T0:periodic']
EQUAL, INSIDE, OUTSIDE = 'exactly equal', 'inside the borderline range', 'OUTSIDE THE RANGE'
COUNTS = ('tp', 'fp', 'fn', 'tn')
SCORE_TOL = 1e-9                                       # scores and thresholds: larger differences are not rounding
NUMBER = re.compile(r'(?<![A-Za-z_])-?\d+\.?\d*(?:[eE][-+]?\d+)?')
FUTURE = (9, 14, 24)                                   # PLAN_71 section 3, point 5
# policies that use nothing from later windows. The matched and the random-time schedule take their number of purchases from
# the whole stream (runner.run_stream), so they are retrospective by design and are not part of this test.
ONLINE = {'T1': ['frozen', 'triggered', 'periodic_fixed', 'triggered_replace', 'full_cumulative'], 'T2': ['triggered'], 'T0': ['triggered']}


# ---------------------------------------------------------------- a copy of the counts of every window
def feasible(p, y):
    """Lowest and highest FN and FP if a probability within BORDER of 0.5 can fall on either side (rule of notebook 49)."""
    pred, near, a = p[:, 1] > p[:, 0], np.abs(p[:, 1] - 0.5) < BORDER, np.asarray(y) == 1
    fn, fp = int((a & ~pred & ~near).sum()), int((~a & pred & ~near).sum())
    return dict(fn_min=fn, fn_max=fn + int((a & near).sum()), fp_min=fp, fp_max=fp + int((~a & near).sum()))


@contextlib.contextmanager
def watch():
    """Yields a list that receives (record, windows) for every policy run of the frozen code."""
    seen, probs = [], []; keep = runner.Detector, runner.run_policy, M._policy_record
    class Watched(runner.Detector):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); original = self.rf.predict_proba
            def predict_proba(X):                      # RandomForestClassifier.predict takes its class from this very array
                p = original(X); probs.append(np.array(p)); return p
            self.rf.predict_proba = predict_proba
    def run_policy(policy, Xw, yw, *a, **k):
        probs.clear(); r = keep[1](policy, Xw, yw, *a, **k); masks = k.get('masks')
        assert len(probs) == len(yw), 'not one prediction per window'
        for t, (w, p) in enumerate(zip(r['per_window'], probs)):
            y = np.asarray(yw[t]); w.update(feasible(p, y))
            assert w['fn_min'] <= w['fn'] <= w['fn_max'] and w['fp_min'] <= w['fp'] <= w['fp_max'], 'a count outside its own range'
            if masks is not None:
                m = np.asarray(masks[t], bool); w.update({f'{n}_u': v for n, v in feasible(p[m], y[m]).items()})
        probs.clear(); return r
    def record(run, budget):
        out = keep[2](run, budget); seen.append((out, [dict(w) for w in run['per_window']])); return out
    runner.Detector, runner.run_policy, M._policy_record = Watched, run_policy, record
    try:
        yield seen
    finally:
        runner.Detector, runner.run_policy, M._policy_record = keep


def repeat_stream(S, X, fam, H, s, control_rows, *, seed, rf_kw=None):
    """One stream of notebook 45, exactly as its notebook calls it, plus the counts of every window."""
    A = assemble(S, X, fam, s, row_hash=H)
    with watch() as seen:
        r = M.run_one_stream(A, S, s, control_rows, X, seed=seed, rf_kw=rf_kw)
    r['unseen_share'] = float(np.mean(np.concatenate(A['unseen'])))
    windows = {p: next(w for q, w in seen if q is rec) for p, rec in r['policies'].items()}
    assert list(windows) and set(windows) == set(POLICIES) and len(seen) == len(POLICIES), 'a policy run is missing'
    for p, w in windows.items():
        c = {k: sum(x[k] for x in w) for k in COUNTS}
        assert FN_COST * c['fn'] + FP_COST * c['fp'] == r['policies'][p]['all_num'] and sum(c.values()) == M.FLOWS_STREAM, f'{p}: windows do not add up to the total'
    return r, windows


# ---------------------------------------------------------------- the repeat against the saved record
def same(a, b):
    if isinstance(a, (list, tuple, np.ndarray)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b or (a != a and b != b)


def compare_policy(new, windows, old):
    """One policy run. Returns (outcome, list of differences)."""
    out, bad = [], False
    for k in ('labels', 'retrain_windows', 'retrains', 'fires', 'quiet_false_fires', 'unused_budget', 'all_n', 'drift_n', 'noonset_n', 'unseen_n'):
        if not same(new[k], old[k]):
            out.append(dict(what=k, saved=str(old[k]), repeat=str(new[k]))); bad = True
    for part, saved in saved_counts(old).items():
        for name, v in zip(('fn', 'fp'), saved):
            x, lo, hi = (sum(windows[t][name + e] for t in PARTS[part]) for e in ('', '_min', '_max'))
            if x != v:
                out.append(dict(what=f'{name}, {part}', saved=int(v), repeat=x, lowest=lo, highest=hi)); bad |= not lo <= v <= hi
    lo, hi = (sum(FN_COST * w[f'fn_{e}_u'] + FP_COST * w[f'fp_{e}_u'] for w in windows) for e in ('min', 'max'))
    if new['unseen_num'] != old['unseen_num']:
        out.append(dict(what='error total, unseen rows', saved=old['unseen_num'], repeat=new['unseen_num'], lowest=lo, highest=hi)); bad |= not lo <= old['unseen_num'] <= hi
    rest = [k for k in old if k != 'fit_s' and not same(new.get(k), old[k])]
    if rest and not out:                               # a saved rate or delay differs although every count agrees
        out.append(dict(what='other fields', saved=', '.join(rest), repeat='')); bad = True
    return (OUTSIDE if bad else INSIDE if out else EQUAL), out


def count_rows(windows, old):
    """FN and FP totals of notebook 45 and of the repeat for every policy run, with borderline rows and feasible ranges. Predictions of
    single rows were not saved in notebook 45, so the number of changed predictions is not known and is not given."""
    rows = []
    for p, w in windows.items():
        saved = sum(saved_counts(old['policies'][p]).values()); tot = lambda k: sum(x[k] for x in w)
        rows.append(dict(policy=p, fn_saved=int(saved[0]), fn_repeat=tot('fn'), fn_difference=abs(int(saved[0]) - tot('fn')), fn_lowest=tot('fn_min'), fn_highest=tot('fn_max'),
                         fp_saved=int(saved[1]), fp_repeat=tot('fp'), fp_difference=abs(int(saved[1]) - tot('fp')), fp_lowest=tot('fp_min'), fp_highest=tot('fp_max'),
                         borderline_attack_rows=tot('fn_max') - tot('fn_min'), borderline_benign_rows=tot('fp_max') - tot('fp_min')))
    return rows


def compare_stream(new, windows, old):
    """Every policy, threshold, score, alarm and purchase of one stream against the record of notebook 45. Returns table rows."""
    rows = []; assert new['stream'] == old['stream'] and list(old['policies']) == list(new['policies']), 'records of different runs'
    def add(kind, name, outcome, diff, largest=0.0):
        rows.append(dict(kind=kind, run=name, outcome=outcome, differences=len(diff), largest_difference=largest, detail='; '.join(str(d) for d in diff)))
    for p in old['policies']:
        add('policy', p, *compare_policy(new['policies'][p], windows[p], old['policies'][p]))
    def numbers(kind, name, a, b, decisions=True, detail=()):
        a, b = np.asarray(a, float), np.asarray(b, float); d = float(np.max(np.abs(a - b))) if a.shape == b.shape else np.inf
        add(kind, name, OUTSIDE if not decisions or not d <= SCORE_TOL else EQUAL if d == 0 else INSIDE, list(detail), d)
    for t, o in old['trig'].items():
        n = new['trig'][t]; wrong = [k for k in ('fires', 'purchases') if list(n[k]) != list(o[k])]
        numbers('trigger', t, [n['tau'], n['tau_disjoint'], n['tau_perm'], *n['scores']], [o['tau'], o['tau_disjoint'], o['tau_perm'], *o['scores']], not wrong, wrong)
    for k, v in old['score_fixed'].items():
        numbers('fixed-reference score', k, new['score_fixed'][k], v)
    assert set(old['control']) == set(new['control']), 'controls of different triggers'
    for t, o in old['control'].items():
        numbers('control', t, [0], [0], list(new['control'][t]['fires']) == list(o['fires']))
    frozen, diff, bad = windows['T1:frozen'], [], False
    for t, w in enumerate(frozen):                     # the only counts per window that notebook 45 saved
        fn = round((1 - old['frozen_recall'][t]) * (w['tp'] + w['fn'])); fp = round(old['frozen_cost'][t] * M.WIN - FN_COST * fn)
        for name, v in (('fn', fn), ('fp', fp)):
            if v != w[name]:
                diff.append(dict(window=t, what=name, saved=v, repeat=w[name])); bad |= not w[f'{name}_min'] <= v <= w[f'{name}_max']
    add('frozen, per window', 'T1:frozen', OUTSIDE if bad else INSIDE if diff else EQUAL, diff)
    numbers('share of unseen rows', 'stream', new['unseen_share'], old['unseen_share'])
    return rows


def compare_tables(new, old, keys, tol=1e-9):
    """Two result tables with the same rows: list of cells that differ (numbers by more than tol, everything else at all)."""
    out = []; a, b = new.reset_index(drop=True), old.reset_index(drop=True)
    if len(a) != len(b) or set(a.columns) != set(b.columns):
        return [dict(row='', column='', saved=f'{b.shape}', repeat=f'{a.shape}')]
    for i in range(len(b)):
        for c in b.columns:
            x, y = a[c][i], b[c][i]; tx, ty = str(x), str(y)
            if tx == ty or (pd.isna(x) if np.isscalar(x) or x is None else False) and (pd.isna(y) if np.isscalar(y) or y is None else False):
                continue
            nx, ny = NUMBER.findall(tx), NUMBER.findall(ty)       # also numbers inside a list that was saved as text
            ok = NUMBER.sub('#', tx) == NUMBER.sub('#', ty) and len(nx) == len(ny) > 0 and all(abs(float(p) - float(q)) <= tol for p, q in zip(nx, ny))
            if not ok:
                out.append(dict(row=' | '.join(str(b[k][i]) for k in keys), column=c, saved=ty, repeat=tx))
    return out


def conclusions(T):
    """What is read from the tests of notebook 45: {test: {reading: value}}."""
    out = {}; yes = lambda v: str(v) == 'True'
    for r in T.to_dict('records'):
        c = dict(below_5_percent=bool(r['p'] < 0.05), two_sided_below_5_percent=bool(r['p_two_sided'] < 0.05), sign=int(np.sign(r['median'])))
        if str(r['test']).startswith('H1'):
            c.update(supported=yes(r['supported']), harm=yes(r['harm']), ten_percent=yes(r['practical_threshold_met']))
        elif str(r['test']).startswith('S'):
            c.update(holm=yes(r['significant_holm']))
        out[r['test']] = c
    return out


def compare_inference(new, old):
    """Tests of the repeat beside those of notebook 45. `same_conclusion` False on any row triggers the stop rule."""
    a, b, rows = conclusions(new), conclusions(old), []; N = new.set_index('test'); assert list(a) == list(b), 'different tests'
    for r in old.to_dict('records'):
        n = N.loc[r['test']]; t = r['test']
        rows.append(dict(test=t, p_saved=r['p'], p_repeat=float(n['p']), p_two_sided_saved=r['p_two_sided'], p_two_sided_repeat=float(n['p_two_sided']),
                         holm_saved=r.get('p_holm', np.nan), holm_repeat=n.get('p_holm', np.nan), median_saved=r['median'], median_repeat=float(n['median']),
                         same_p=bool(abs(r['p'] - n['p']) < 1e-12 and abs(r['p_two_sided'] - n['p_two_sided']) < 1e-12), same_conclusion=a[t] == b[t],
                         changed=', '.join(k for k in b[t] if a[t][k] != b[t][k])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- rows by number and by content
def row_checks(S, fam, plan):
    """PLAN_71 section 3, point 2. One line per check: name, ok, detail."""
    out = []; add = lambda name, ok, detail='': out.append(dict(check=name, ok=bool(ok), detail=str(detail)))
    own = S[S.stream >= 0]; cal = S[S.stream < 0]; ev = own[own.window >= 0]
    add('classes in the index equal the classes in the data', (np.asarray(fam)[S.row.to_numpy()] == S.family.to_numpy()).all())
    add('no row number twice inside a stream', not own.duplicated(['stream', 'row']).any(), int(own.duplicated(['stream', 'row']).sum()))
    add('no row number in two streams', (own.groupby('row').stream.nunique() == 1).all(), int((own.groupby('row').stream.nunique() > 1).sum()))
    add('calibration rows are in no stream', not np.isin(cal.row, own.row).any() and not cal.row.duplicated().any(), len(cal))
    add('calibration rows are benign', (cal.family == 'benign').all())
    n = ev.assign(a=ev.family != 'benign').groupby(['stream', 'window']).a.agg(['size', 'sum'])
    add('150 windows of 2,000 rows with 100 attacks', len(n) == 150 and (n['size'] == 2_000).all() and (n['sum'] == 100).all())
    good = True
    for s, g in own.groupby('stream'):
        f = lambda q: set(q.family) - {'benign'}; warm, quiet, a, b = f(g[g.window < 0]), f(g[g.window.between(0, 9)]), f(g[g.window.between(10, 19)]), f(g[g.window.between(20, 29)])
        w = g[g.window < 0]; good &= warm == quiet and len(warm) == len(a) == len(b) == 1 and len(warm | a | b) == 3 and len(w) == 11_000 and (w.family == 'benign').sum() == 10_000
    add('warm-up of 10,000 + 1,000 rows, the known family before window 10, then one new family for each half', good)
    c = [r for v in plan.values() for r in v.values()]; allc = np.concatenate(c) if c else np.array([], int)
    add('control rows are in no stream and are used once', not np.isin(allc, S.row).any() and len(np.unique(allc)) == len(allc), f'{len(allc)} rows, {len(plan)} of 5 streams')
    return out


SHARED_ON_PURPOSE = [
    ('benign calibration pool', 'one pool of 12,000 rows per dataset, used by its five streams (threshold calibration only)'),
    ('matched controls', 'a control stream keeps the benign rows, warm-up and quiet windows of its real stream (PREREG_45, section 5a)'),
    ('patterns of notebook 70B', 'the rows of the same streams in another order; early gradual windows also use rows of the matched control'),
    ('notebooks 46 to 49 and 70', 'the same 40 streams as notebook 45, with the changes that their plans name'),
]


def content_overlap(S, H, s):
    """Equal feature vectors under different row numbers, for one stream. The first four shares are those of notebook 42."""
    g = S[S.stream == s]; h = lambda q: H[q.row.to_numpy()]; share = lambda q, pool: float(np.isin(h(q), pool).mean())
    att = lambda q: q[q.family != 'benign']; ben = lambda q: q[q.family == 'benign']
    warm, ev = g[g.window < 0], g[g.window >= 0]; new = att(ev[ev.window >= N_QUIET]); others = S[(S.stream >= 0) & (S.stream != s)]
    x = h(ev); _, first = np.unique(x, return_index=True)
    return dict(stream=s, eval_rows_seen_in_warmup=share(ev, h(warm)), eval_benign_seen_in_warmup=share(ben(ev), h(warm)),
                novel_attack_rows_equal_to_warmup_benign=share(new, h(ben(warm))), novel_attack_rows_seen_in_warmup=share(new, h(warm)),
                eval_rows_seen_in_calibration=share(ev, h(S[S.stream < 0])), eval_rows_seen_in_other_streams=share(ev, h(others)),
                eval_rows_repeating_an_earlier_vector=float(1 - len(first) / len(x)),
                eval_attack_rows_equal_to_an_eval_benign_row=share(att(ev), h(ben(ev))))


# ---------------------------------------------------------------- missing values
def median_by_hand(x):
    """Median of the values of one feature without numpy's median functions; None if there is no value."""
    v = np.sort(x[~np.isnan(x)].astype(np.float64)); n = len(v)
    return None if n == 0 else float((v[(n - 1) // 2] + v[n // 2]) / 2)


def missing_values(S, X, s, control_rows, names):
    """PLAN_71 section 3, point 4. One line per feature, and a list of violations of the frozen rule (empty = passed)."""
    g = S[S.stream == s]; seg = dict(warmup=g[g.window < 0].row, calibration=S[S.stream < 0].row, quiet=g[g.window.between(0, 9)].row, drift=g[g.window >= 10].row)
    if control_rows is not None:
        seg['control'] = np.concatenate(list(control_rows.values()))
    D = {k: np.asarray(X[np.asarray(v)], np.float32) for k, v in seg.items()}; med = warmup_medians(D['warmup']); rows, wrong = [], []
    assert len(names) == X.shape[1], 'feature names do not match the data'
    F = {k: fill(d, med) for k, d in D.items()}
    for j, name in enumerate(names):
        want = median_by_hand(D['warmup'][:, j]); value = 0.0 if want is None else want
        if not abs(float(med[j]) - value) <= 1e-6 * max(1.0, abs(value)):
            wrong.append(f'{name}: median {med[j]} instead of {value}')
        why = 'no value in the warm-up' if want is None else 'median of the warm-up is 0' if med[j] == 0 else 'median of the warm-up'
        n = {k: int(np.isnan(d[:, j]).sum()) for k, d in D.items()}
        for k, d in D.items():
            m = np.isnan(d[:, j]); f = F[k][:, j]
            if not ((f[m] == med[j]).all() and (f[~m] == d[~m, j]).all()):
                wrong.append(f'{name}, {k}: filled with something else, or an existing value was changed')
        total = sum(n.values())
        rows.append(dict(stream=s, feature=name, median=float(med[j]), filled_from=why, warmup_values=int(len(D['warmup']) - n['warmup']), **{f'missing_{k}': v for k, v in n.items()},
                         missing=total, filled_with_0=total if med[j] == 0 else 0))
    return pd.DataFrame(rows), wrong


def missing_summary(T):
    """One line per dataset and stream. The two reasons for a 0 are kept apart, and zeros are reported as zeros."""
    out = []
    for (ds, s), g in T.groupby(['dataset', 'stream'], sort=False):
        none, zero = g.filled_from == 'no value in the warm-up', g.filled_from == 'median of the warm-up is 0'
        out.append(dict(dataset=ds, stream=s, features=len(g), missing_cells=int(g.missing.sum()), features_with_missing=int((g.missing > 0).sum()),
                        features_without_any_warmup_value=int(none.sum()), features_with_median_0=int(zero.sum()),
                        features_with_median_0_and_missing_cells=int((zero & (g.missing > 0)).sum()),
                        cells_filled_with_0_no_warmup_value=int(g.filled_with_0[none].sum()), cells_filled_with_0_median_is_0=int(g.filled_with_0[zero].sum()),
                        cells_filled_with_a_median_not_0=int((g.missing - g.filled_with_0).sum())))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- no use of future data
def choose_future_streams(R):
    """Fixed rule: the first stream with the most T1 purchases, and the first stream without any."""
    n = {(ds, r['stream']): len(r['trig']['T1']['purchases']) for ds, v in R.items() for r in v}
    return dict(purchases=max(n, key=lambda k: n[k]), none=next(k for k, v in n.items() if v == 0))


def future_test(S, X, fam, H, s, other, t, new, windows, *, seed, rf_kw=None):
    """All windows after t are replaced by those of another stream. Everything up to t must stay as in the repeat."""
    A, B = assemble(S, X, fam, s, row_hash=H), assemble(S, X, fam, other, row_hash=H); t0, out = time.time(), []
    for k in ('Xw', 'yw', 'unseen'):
        A[k] = [*A[k][:t + 1], *B[k][t + 1:]]
    for trig, pols in ONLINE.items():
        with watch():
            runs, cal, _ = runner.run_stream(A, trigger=trig, prevalence=0.05, seed=seed, policies=pols, rf_kw=rf_kw)
        old = new['trig'][trig]; tr = runs['triggered']; sc = [w['score'] for w in tr['per_window']]
        upto = lambda v: [x for x in v if x <= t]; buys = lambda W: [w['window'] for w in W if w['labels']]
        d = float(np.max(np.abs(np.array(sc[:t + 1]) - old['scores'][:t + 1])))
        ok = d <= SCORE_TOL and cal['tau_eff'] == old['tau'] and upto(tr['fires']) == upto(old['fires']) and upto(buys(tr['per_window'])) == upto(old['purchases'])
        later = float(np.max(np.abs(np.array(sc[t + 1:]) - old['scores'][t + 1:])))
        out.append(dict(run=f'{trig}: scores, threshold, alarms, purchases', ok=ok, differences=0 if d == 0 else 1, largest_difference=d, changed_later=later > 0))
        for p in pols:
            a, b = runs[p]['per_window'], windows[f'{trig}:{p}']; diff = [(u, k) for u in range(t + 1) for k in COUNTS if a[u][k] != b[u][k]]
            ok = all(a[u]['labels'] == b[u]['labels'] and a[u]['retrained'] == b[u]['retrained'] for u in range(t + 1)) and all(b[u]['fn_min'] <= a[u]['fn'] <= b[u]['fn_max'] and b[u]['fp_min'] <= a[u]['fp'] <= b[u]['fp_max'] for u in range(t + 1))
            out.append(dict(run=f'{trig}:{p}', ok=ok, differences=len(diff), largest_difference=np.nan, changed_later=any(a[u][k] != b[u][k] for u in range(t + 1, M.N_WIN) for k in COUNTS)))
    return dict(stream=s, replaced_by=other, after=t, rows=out, seconds=time.time() - t0)


# ---------------------------------------------------------------- tables of the repeat
def window_table(W):
    """W: {(dataset, stream): {policy: windows}}. FN, FP, TP, TN of every window, all rows and rows unseen in the warm-up."""
    cols = ['window', *COUNTS, 'fn_min', 'fn_max', 'fp_min', 'fp_max', *(f'{c}_u' for c in COUNTS), 'labels', 'retrained']
    return pd.DataFrame([dict(dataset=ds, stream=s, policy=p, **{c: w[c] for c in cols}) for (ds, s), v in W.items() for p, ws in v.items() for w in ws])


def score_table(R):
    return pd.DataFrame([dict(dataset=ds, stream=r['stream'], trigger=t, window=w, score=x, threshold=o['tau'], alarm=w in o['fires'], purchase=w in o['purchases'],
                              control_alarm=w in r['control'][t]['fires'] if t in r['control'] else None)
                         for ds, v in R.items() for r in v for t, o in r['trig'].items() for w, x in enumerate(o['scores'])])


def threshold_table(R):
    return pd.DataFrame([dict(dataset=ds, stream=r['stream'], trigger=t, threshold=o['tau'], largest_disjoint=o['tau_disjoint'], quantile_random=o['tau_perm'],
                              alarms=str(list(o['fires'])), purchases=str(list(o['purchases']))) for ds, v in R.items() for r in v for t, o in r['trig'].items()])


def verdict(C, inference, others):
    """The stop rule of PLAN_71 section 6. C: comparison rows, inference: compare_inference, others: {check: ok}."""
    n = C.outcome.value_counts().to_dict(); stop = []
    if n.get(OUTSIDE, 0):
        stop.append(f'{n[OUTSIDE]} compared runs are outside the borderline range')
    if not inference.same_conclusion.all():
        stop.append('another conclusion in: ' + ', '.join(inference.test[~inference.same_conclusion]))
    stop += [f'failed: {k}' for k, ok in others.items() if not ok]
    kind = 'exact reproduction' if set(n) == {EQUAL} else 'reproduced inside the borderline range, not exact' if not n.get(OUTSIDE, 0) else 'not reproduced'
    return dict(stop=bool(stop), reasons=stop, repeat=kind, outcomes=n, same_p_values=bool(inference.same_p.all()))
