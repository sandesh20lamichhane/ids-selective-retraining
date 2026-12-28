"""Notebook 70 (Paper 2, exploratory): schedules and label budget (70A), gradual and recurring drift (70B), memory (70C).
Written to design/PLAN_70.md.

Designed after notebooks 45-49 were read. `runner.py`, `stats.py`, `triggers.py`, `main45.py`, `main47.py`, `main48.py` and
`main49.py` are used unchanged. Schedules and row selection come from design/schedules_70.py and design/patterns_70.py, which
are part of the frozen plan. Every model is the pre-registered random forest.

A run of a schedule is stored as an array (30 windows x TP, FP, FN, TN). All means are exact fractions until a test or a table.
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.append(str(Path(__file__).resolve().parents[2] / 'design'))
import patterns_70 as D70                                                                                     # noqa: E402
import schedules_70 as S70                                                                                    # noqa: E402
from src.paper2 import main49 as N                                                                            # noqa: E402
from src.paper2.main45 import FLOWS_STREAM, N_WIN, WIN, practical, test_row                                   # noqa: E402
from src.paper2.main47 import Replay, sort_cols                                                               # noqa: E402
from src.paper2.main48 import CONFIGS, MMD, N_BEN, Scorer, choose_rows, holm_table, leave_out, operate, pair_name  # noqa: E402
from src.paper2.runner import FN_COST, FP_COST, N_QUIET, RF_KW                                                # noqa: E402
from src.paper2.triggers import fill, warmup_medians                                                          # noqa: E402

FIXED, MATCHED = S70.FIXED, {n: S70.matched(n) for n in range(1, 6)}
OFFSETS = {n: S70.offsets(MATCHED[n]) for n in range(1, 6)}
FIXED_OFFSETS = S70.offsets(FIXED)
TRIGGERS, NEW = ['T1', *CONFIGS], ('gradual', 'recurring')
DRIFT = range(N_QUIET, N_WIN)
EVENTS = dict(sudden={'A': range(10, 20), 'B': range(20, 30)}, gradual={'A': range(10, 20), 'B': range(20, 30)},
              recurring={'A first': range(10, 15), 'B first': range(15, 20), 'A return': range(20, 25), 'B return': range(25, 30)})
BEFORE_LABELS = {'A return, before new labels': range(20, 23), 'B return, before new labels': range(25, 29)}
OTHER_PERIODS = {'A return, after new labels': range(23, 25), 'B return, after new labels': range(29, 30), 'whole stream': range(N_WIN)}
FIRST_FIVE = {'sudden': {'A': 10, 'B': 20}, 'gradual': {'A': 10, 'B': 20}, 'recurring': {'A': 10, 'B': 15}}
TOL = dict(T1=1e-9, KS=1e-9, MMD=1e-5, C2ST=1e-5)      # largest accepted difference of a quiet-window score from its saved value


# ---------------------------------------------------------------- runs
def counts(per_window):
    return np.array([[w[k] for k in ('tp', 'fp', 'fn', 'tn')] for w in per_window], dtype=np.int32)


def num(c, windows=slice(None)):
    """10 FN + FP over the given windows, a whole number."""
    c = c[list(windows)] if not isinstance(windows, slice) else c[windows]
    return int(FN_COST * c[:, 2].sum() + FP_COST * c[:, 1].sum())


def arriving(pattern, t):
    """The family whose arrival or return covers window t."""
    if t < N_QUIET:
        return None
    return 'A' if (t < 20 if pattern != 'recurring' else t // 5 % 2 == 0) else 'B'


def composition(pattern, rows, windows, fam_at):
    """Purchased rows by class. rows: positions bought in each purchase; fam_at: {window: class of all 2,000 positions}."""
    out = []
    for t, r in zip(windows, rows):
        f = fam_at[t][r]; n = {c: int((f == c).sum()) for c in ('benign', 'known', 'A', 'B')}; new = arriving(pattern, t)
        assert sum(n.values()) == N.LABELS
        out.append(dict(window=t, **n, arriving=new or 'none', arriving_rows=n[new] if new else np.nan))
    return out


def exposure(pattern, bought):
    """For windows 10-29: rows of the arriving family that were bought before the window."""
    return [sum(b[arriving(pattern, t)] for b in bought if b['window'] < t) for t in DRIFT]


def predicted(pattern, schedule, i, s, cache={}):
    """What design/patterns_70.py predicts for each purchase, without data."""
    if 'fam' not in cache:
        own, ctl = {t: np.arange(100) for t in DRIFT}, {t: np.arange(100) for t in DRIFT}
        cache['fam'] = {p: D70.build(p, own, ctl)[1] for p in D70.PATTERNS}
    if s not in cache:
        cache[s] = {(s, t): D70.attack_positions(s, t) for t in range(N_WIN)}
    return D70.composition(pattern, schedule, i, s, cache['fam'], cache[s])


def replay(pattern, A, Xw, fam_at, plans, *, i, seed, rf_kw=None):
    """All schedules on one version of the stream with cumulative memory. Returns {windows: record}, runs of main49.replay and models."""
    runs, models = N.replay('RF', rf_kw or RF_KW, A['warm'], A['warm_y'], Xw, A['yw'], plans, seed); out = {}
    for w, r in runs.items():
        bought = composition(pattern, r['rows'], w, fam_at); want = predicted(pattern, w, i, A['stream'])
        same = [{k: b[k] for k in ('window', 'benign', 'known', 'A', 'B', 'arriving')} == {k: p[k] for k in ('window', 'benign', 'known', 'A', 'B', 'arriving')} for b, p in zip(bought, want)]
        assert len(bought) == len(want) == len(w) and all(same), f'{pattern}, {w}: the purchased rows differ from the prediction of the plan'
        out[w] = dict(counts=counts(r['per_window']), bought=bought, exposure=exposure(pattern, bought))
    return out, runs, models


def replay_newest(A, Xw, schedule, *, seed, rf_kw=None):
    """One schedule that keeps the warm-up and only the newest purchase."""
    rows = N.purchased_rows(schedule, [len(x) for x in Xw], seed); ends = [*schedule[1:], N_WIN - 1]; start = [*schedule, N_WIN - 1][0]
    def job(k):
        X, y = A['warm'], A['warm_y']; use = range(0, start + 1)
        if k is not None:
            t, r = schedule[k], rows[k]; X, y = np.concatenate([X, Xw[t][r]]), np.concatenate([y, A['yw'][t][r]]); use = range(t + 1, ends[k] + 1)
        return delayed(N._fit_and_score)('RF', rf_kw or RF_KW, X, y, [Xw[t] for t in use], [A['yw'][t] for t in use])
    parts = Parallel(n_jobs=N.JOBS)(job(k) for k in [None, *range(len(schedule))])
    c = counts([w for _, per in parts for w in per]); assert len(c) == N_WIN
    return c


def prepare(S, X, fam, plan, s, A, *, i, seed):
    """Filled arrays, row numbers and classes of one stream. A: runner.assemble."""
    med = warmup_medians(A['warm_X']); rows = choose_rows(S, fam, plan, s, i=i, seed=seed); ss = S[S.stream == s]
    own, control = ({t: rows[k][t][N_BEN:] for t in DRIFT} for k in ('real', 'ctrl')); order = {t: ss[ss.window == t].row.to_numpy() for t in range(N_WIN)}
    P = dict(stream=s, med=med, warm=fill(A['warm_X'], med), warm_y=A['warm_y'], yw=A['yw'], Xw=[fill(x, med) for x in A['Xw']], rows=rows, own=own, control=control,
             positions={t: np.flatnonzero(A['yw'][t] == 1) for t in range(N_WIN)}, order=order, benign=ss.row[(ss.segment == 'warmup') & (ss.family == 'benign')].to_numpy())
    for t, p in P['positions'].items():
        assert np.array_equal(p, D70.attack_positions(s, t)), f'stream {s}, window {t}: attack rows are not where the plan expects them'
        assert np.array_equal(order[t][p], rows['real'][t][N_BEN:]), f'stream {s}, window {t}: slot order'
    fa, fb = (np.unique(fam[np.concatenate([own[t] for t in w])]) for w in (range(10, 20), range(20, 30)))
    P['classes'] = {rows['known_family']: 'known', fa[0]: 'A', fb[0]: 'B', 'benign': 'benign'}; assert len(fa) == len(fb) == 1 and len(P['classes']) == 4
    return P


def version(P, X, fam, pattern):
    """One pattern: attack rows per window (slot order), filled windows and classes in the stored positions. Checked against the plan."""
    slots, family = D70.build(pattern, P['own'], P['control']); Xw, fam_at, used = [], {}, []
    for t in range(N_WIN):
        order = P['order'][t].copy()
        if t in slots:
            order[P['positions'][t]] = slots[t]
        keep = np.ones(WIN, bool); keep[P['positions'][t]] = False; assert np.array_equal(order[keep], P['order'][t][keep]), 'benign rows changed'
        x = P['Xw'][t].copy(); x[P['positions'][t]] = fill(X[order[P['positions'][t]]], P['med']); Xw.append(x); used.append(order)
        fam_at[t] = np.array([P['classes'][f] for f in fam[order]], dtype=object)
        assert t < N_QUIET or list(fam_at[t][P['positions'][t]]) == list(family[t]), f'{pattern}, window {t}: families differ from design/patterns_70.csv'
    everything = np.concatenate([*used, P['rows']['warm']]); assert len(np.unique(everything)) == len(everything), f'{pattern}: a row is used twice in the stream'
    if pattern == 'sudden':
        assert all(np.array_equal(a, b) for a, b in zip(used, P['order'].values())) and all(np.array_equal(a, b) for a, b in zip(Xw, P['Xw'])), 'the builder does not return the original stream'
    return dict(slots=slots, Xw=Xw, fam_at=fam_at)


# ---------------------------------------------------------------- 70A and the consistency checks
def check_forest(runs, plans, r45, r48, r49):
    """Saved totals of notebooks 45 and 48 (feasible ranges, as in notebook 49) and, window by window, the replay saved by notebook 49."""
    diff = N.check_forest(runs, plans, r45, r48)
    for w, per in r49['windows']['RF'].items():
        for t in range(N_WIN):
            diff += N.compare(f'notebook 49, {w}, window {t}', (per[t]['fn'], per[t]['fp']), runs[w]['per_window'], [t])
    return diff


def run_a(P, V, r45, r48, r49, *, i, seed, rf_kw=None):
    """70A for one stream: saved schedules, all offsets, the shifted fixed schedule and the random schedules."""
    t0 = time.time(); s = P['stream']; plans = N.schedules(r45, r48); rnd = S70.random_schedules(i, s)
    every = {*plans.values(), *FIXED_OFFSETS, *(w for n in OFFSETS for w in OFFSETS[n]), *(w for v in rnd.values() for w in v)}
    out, runs, models = replay('sudden', P, V['Xw'], V['fam_at'], every, i=i, seed=seed, rf_kw=rf_kw); diff = check_forest(runs, plans, r45, r48, r49)
    saved = {p: dict(num=(r45 if p.startswith('T1:') else r48)['policies'][p]['all_num'], labels=len(w) * N.LABELS) for p, w in plans.items()}
    return dict(stream=s, plans=plans, random=rnd, runs=out, saved=saved, forest_differences=diff, models=models, seconds=time.time() - t0)


# ---------------------------------------------------------------- 70B
def detect(P, V, X, pattern, r45, recA):
    """T1 and the six configurations on one pattern, with saved thresholds. The quiet windows must repeat the saved scores."""
    get = lambda r: fill(X[r], P['med']); real = [P['rows']['real'][t] if t < N_QUIET else np.r_[P['rows']['real'][t][:N_BEN], V['slots'][t]] for t in range(N_WIN)]
    windows = {**P['rows']['refs'], **{('q' if t < N_QUIET else pattern, t): real[t] for t in range(N_WIN)}}; out = {}
    def check(name, new, old, tol):
        d = float(np.max(np.abs(np.array(new['scores'][:N_QUIET]) - old['scores'][:N_QUIET]))); early = lambda x: [t for t in x['fires'] if t < N_QUIET]
        assert d <= tol and early(new) == early(old), f'{pattern}, {name}: quiet windows differ from the saved run (largest difference {d:.2g})'
        return d
    a = Replay(sort_cols(get(P['benign'])), [sort_cols(get(r)) for r in real]).run(r45['trig']['T1']['tau'])
    out['T1'] = dict(fires=a['fires'], purchases=a['purchases'], scores=a['scores'], tau=r45['trig']['T1']['tau'], control_fires=list(r45['control']['T1']['fires']),
                     quiet_difference=check('T1', a, r45['trig']['T1'], TOL['T1']))
    mmd = MMD(get(P['benign']), get(P['rows']['bandwidth']))
    for d in ('KS', 'MMD', 'C2ST'):
        sc = Scorer(d, get, windows, mmd)
        for r in ('R0', 'R1'):
            cf = recA['configs'][f'{d}_{r}']
            if not cf['defined']:
                out[f'{d}_{r}'] = None; continue
            o = operate(sc, r, cf['tau'], pattern)
            out[f'{d}_{r}'] = dict(fires=o['fires'], purchases=o['purchases'], scores=o['scores'], tau=cf['tau'], control_fires=list(cf['ctrl']['fires']),
                                   quiet_difference=check(f'{d}_{r}', o, cf['real'], TOL[d]))
        del sc
    return out


def run_b(P, X, fam, recA, r45, a, *, i, seed, rf_kw=None):
    """70B for one stream. a: the 70A record (its frozen run is the reference for the rows that do not change)."""
    t0 = time.time(); out = dict(stream=P['stream'], patterns={}); frozen = a['runs'][()]['counts']
    for p in NEW:
        V = version(P, X, fam, p); t1 = time.time(); det = detect(P, V, X, p, r45, recA); t2 = time.time()
        plans = {'frozen': (), 'fixed': FIXED}
        for c, d in det.items():
            if d is not None:
                plans[f'{c}:triggered'] = tuple(d['purchases']); plans[f'{c}:periodic'] = MATCHED[len(d['purchases'])] if d['purchases'] else ()
        used = sorted({len(w) for w in plans.values() if w}); every = {*plans.values(), *(w for n in used for w in OFFSETS[n])}
        runs, _, models = replay(p, P, V['Xw'], V['fam_at'], every, i=i, seed=seed, rf_kw=rf_kw); f = runs[()]['counts']
        # the frozen model gives the same answer to the same row, so these counts are known in advance
        assert np.array_equal(f[:N_QUIET], frozen[:N_QUIET]) and np.array_equal(f[:, 1], frozen[:, 1]), f'{p}: frozen run differs on rows that did not change'
        source = {t: t for t in range(N_WIN)} | ({t: t + 5 for t in range(15, 20)} | {t: t - 5 for t in range(20, 25)} if p == 'recurring' else {})
        assert p != 'recurring' or all(f[t, 2] == frozen[k, 2] for t, k in source.items()), 'recurring: frozen misses do not follow the moved rows'
        out['patterns'][p] = dict(detection=det, plans=plans, runs=runs, models=models, seconds_detection=t2 - t1, seconds=time.time() - t1)
    out['models'] = sum(v['models'] for v in out['patterns'].values()); out['seconds'] = time.time() - t0
    return out


# ---------------------------------------------------------------- 70C
def run_c(P, X, fam, a, b, *, seed, rf_kw=None):
    """70C for one stream: the fixed schedule with only the newest purchase. The arm that keeps everything is part of 70A and 70B."""
    t0 = time.time(); out = dict(stream=P['stream'], newest={}, everything={}, known_new_rows={})
    for p, runs in (('sudden', a['runs']), ('recurring', b['patterns']['recurring']['runs'])):
        c = replay_newest(P, version(P, X, fam, p)['Xw'], FIXED, seed=seed, rf_kw=rf_kw); full = runs[FIXED]
        assert np.array_equal(c[:FIXED[1] + 1], full['counts'][:FIXED[1] + 1]), f'{p}: the arms differ before the second purchase'
        out['newest'][p], out['everything'][p] = c, full['counts']
        out['known_new_rows'][p] = {arm: [sum(x[arriving(p, t)] for x in ([y for y in full['bought'] if y['window'] < t][k:])) for t in DRIFT] for arm, k in (('everything', 0), ('newest', -1))}
    out['models'] = 2 * (len(FIXED) + 1); out['seconds'] = time.time() - t0
    return out


# ================================================================ tables. RA, RB, RC: {dataset: [records]}
med = lambda x: float(np.median([float(v) for v in x]))
cost = lambda r, w, sel=slice(None): num(r['runs'][w]['counts'], sel)
frac = lambda n, k=1: Fraction(int(n), k * FLOWS_STREAM)


def mean_num(r, group):
    """Exact mean error of a list of schedules in one stream."""
    return frac(sum(cost(r, w) for w in group), len(group))


def stream_values(R, f):
    """{dataset: [f(record) of every stream]}."""
    return {ds: [f(r) for r in v] for ds, v in R.items()}


def dataset_mean(values):
    return {ds: sum(v, Fraction(0)) / len(v) for ds, v in values.items()}


def effect_row(name, d, base, alternative, labs):
    rel = practical(d, base); t = test_row(name, d, alternative); m = med(rel.values())
    return dict(t, harm=bool(t['p_two_sided'] < 0.05 and t['median'] < 0 and t['ci_high'] < 0), median_relative_reduction=m, meets_10_percent=m >= 0.10,
                **{k: float(v) for k, v in d.items()}, **{f'relative {k}': v for k, v in rel.items()}, **leave_out(d, labs), relative_leave_out=leave_out(rel, labs))


# ---------------------------------------------------------------- 70A tables
def trigger_view(RA, t):
    """Per stream: (number of purchases, saved error of the triggered run)."""
    return stream_values(RA, lambda r: (len(r['plans'][f'{t}:triggered']), frac(r['saved'][f'{t}:triggered']['num'])))


def comparator(r, t, group):
    """Mean error of the schedules in group(n) with as many purchases as the trigger made. No purchase: the saved frozen run."""
    n = len(r['plans'][f'{t}:triggered'])
    return mean_num(r, group(r, n)) if n else frac(r['saved']['T1:frozen']['num'])


offset_group = lambda r, n: OFFSETS[n]
random_group = lambda r, n: OFFSETS[1] if n == 1 else r['random'][n]


def difference(RA, t, group):
    tr = {ds: [e for _, e in v] for ds, v in trigger_view(RA, t).items()}; base = stream_values(RA, lambda r: comparator(r, t, group))
    for ds, v in RA.items():
        for r, a, b in zip(v, base[ds], tr[ds]):
            assert r['plans'][f'{t}:triggered'] or a == b, f'{ds}: a stream without a purchase has a difference'
    return dataset_mean({ds: [a - b for a, b in zip(base[ds], tr[ds])] for ds in RA}), dataset_mean(base)


def timing_tests(RA, labs, group=offset_group):
    """Mean of the offset schedules minus triggered. T1 (one-sided) and the six configurations (Holm over six)."""
    rows = []
    for t in TRIGGERS:
        d, base = difference(RA, t, group); n = [k for v in trigger_view(RA, t).values() for k, _ in v]
        x = effect_row(t, d, base, 'greater', labs); assert x['m'] <= sum(any(k for k, _ in v) for v in trigger_view(RA, t).values())
        rows.append(dict(x, streams=len(n), streams_without_purchase=sum(k == 0 for k in n)))
    return pd.DataFrame(rows[:1]), holm_table(rows[1:])


def random_table(RA, labs):
    """Mean of the random schedules minus triggered, with the sampling error of the 20 schedules. No test."""
    rows = []
    for t in TRIGGERS:
        d, base = difference(RA, t, random_group); rel = practical(d, base); se = {}
        for ds, v in RA.items():
            q = [random_error([cost(r, w) for w in r['random'][n]]) if (n := len(r['plans'][f'{t}:triggered'])) > 1 else 0.0 for r in v]; se[ds] = float(np.sqrt(np.sum(np.square(q))) / len(v))
        for ds in RA:
            rows.append(dict(trigger=t, dataset=ds, difference=float(d[ds]), relative=rel[ds], sampling_error=se[ds],
                             sign='equal' if d[ds] == 0 else 'uncertain from the draw of schedules' if abs(float(d[ds])) < 2 * se[ds] else 'lower error' if d[ds] > 0 else 'higher error'))
        rows.append(dict(trigger=t, dataset='median', difference=med(d.values()), relative=med(rel.values()), sampling_error=np.nan, sign=''))
    return pd.DataFrame(rows)


def random_error(nums):
    """Standard error of the mean over a random sample of schedules, in units of weighted error."""
    return float(np.std(np.array(nums, float), ddof=1) / np.sqrt(len(nums)) / FLOWS_STREAM)


def share_beaten(RA):
    """Share of the offset and random schedules with higher error than the trigger (ties count one half), streams with purchases only."""
    rows = []
    for t in TRIGGERS:
        for ds, v in RA.items():
            for r in v:
                n = len(r['plans'][f'{t}:triggered'])
                if n:
                    e = r['saved'][f'{t}:triggered']['num']; f = lambda g: float(np.mean([(c > e) + 0.5 * (c == e) for c in (cost(r, w) for w in g(r, n))]))
                    rows.append(dict(trigger=t, dataset=ds, stream=r['stream'], purchases=n, windows=str(list(r['plans'][f'{t}:triggered'])), offsets_beaten=f(offset_group), random_beaten=f(random_group)))
    return pd.DataFrame(rows, columns=['trigger', 'dataset', 'stream', 'purchases', 'windows', 'offsets_beaten', 'random_beaten'])


def rank(values, x):
    """Rank of x among values (x included), 1 = lowest, ties share the average rank."""
    return sum(v < x for v in values) + (sum(v == x for v in values) + 1) / 2


NAMED = [('matched', MATCHED[n], OFFSETS[n]) for n in range(1, 6)] + [('fixed', FIXED, FIXED_OFFSETS)]


def named_schedules(RA):
    """Each named schedule among its offsets, by dataset (all streams). Best and worst are chosen in hindsight."""
    rows = []
    for name, w, group in NAMED:
        here = []
        for ds, v in RA.items():
            total = {g: sum(cost(r, g) for r in v) for g in group}; k = len(v) * FLOWS_STREAM; mean = Fraction(sum(total.values()), len(group) * k); own = Fraction(total[w], k)
            best, worst = min(group, key=lambda g: (total[g], g)), max(group, key=lambda g: (total[g], g))
            here.append(dict(schedule=name, windows=str(list(w)), purchases=len(w), dataset=ds, error=float(own), offsets=len(group), mean_of_offsets=float(mean), difference=float(own - mean),
                             relative_difference=float((own - mean) / mean) if mean else np.nan, higher_than_mean=own > mean, rank=rank(list(total.values()), total[w]),
                             median_stream_rank=med(rank([cost(r, g) for g in group], cost(r, w)) for r in v),
                             best_offset_in_hindsight=str(list(best)), best_error=float(Fraction(total[best], k)), worst_offset_in_hindsight=str(list(worst)), worst_error=float(Fraction(total[worst], k))))
        rows += here
    return pd.DataFrame(rows)


def five_purchases(RA):
    """The two schedules with 2,500 labels, their offset means and the random mean: error reduction against frozen, and their place among the random schedules."""
    f = {'fixed (4, 10, 16, 22, 28)': lambda r: frac(cost(r, FIXED)), 'mean of the 5 positions of the fixed schedule': lambda r: mean_num(r, FIXED_OFFSETS),
         'matched (4, 9, 14, 19, 24)': lambda r: frac(cost(r, MATCHED[5])), 'mean of the 9 positions of the matched schedule': lambda r: mean_num(r, OFFSETS[5]),
         'mean of the 20 random schedules': lambda r: mean_num(r, r['random'][5])}
    frozen = dataset_mean(stream_values(RA, lambda r: frac(cost(r, ())))); E = {k: dataset_mean(stream_values(RA, g)) for k, g in f.items()}; rows = []
    for k, e in E.items():
        rel = practical({d: frozen[d] - e[d] for d in RA}, frozen); rows.append(dict(row=k, quantity='relative reduction against frozen', **rel, median=med(rel.values())))
    a, b = E['matched (4, 9, 14, 19, 24)'], E['fixed (4, 10, 16, 22, 28)']; d = {k: a[k] - b[k] for k in RA}
    rows.append(dict(row='matched minus fixed', quantity='weighted error', **{k: float(v) for k, v in d.items()}, median=med(d.values())))
    for name, w in (('fixed', FIXED), ('matched', MATCHED[5])):
        x = {ds: float(np.mean([np.mean([(c < cost(r, w)) + 0.5 * (c == cost(r, w)) for c in (cost(r, g) for g in r['random'][5])]) for r in v])) for ds, v in RA.items()}
        rows.append(dict(row=name, quantity='share of the random schedules with lower error', **x, median=med(x.values())))
    return pd.DataFrame(rows)


def single_purchase(RA):
    """Error reduction against frozen for one purchase in each window 0-28."""
    rows = []
    for (w,) in OFFSETS[1]:
        d = dataset_mean(stream_values(RA, lambda r: frac(cost(r, ()) - cost(r, (w,))))); base = dataset_mean(stream_values(RA, lambda r: frac(cost(r, ())))); rel = practical(d, base)
        rows.append(dict(window=w, **rel, median=med(rel.values()), lowest=min(rel.values()), highest=max(rel.values()), datasets_better=sum(v > 0 for v in d.values())))
    return pd.DataFrame(rows)


def delay(w, event):
    """Windows from the arrival to the first purchase inside the event. None: no purchase in the event."""
    inside = [v for v in w if v in event]
    return inside[0] - event[0] if inside else None


def schedule_rows(RA, RB):
    """One row per stream, pattern and schedule: error, labels, coverage, actual exposure and delays. Missing delay = no purchase in the event."""
    rows = []
    def add(ds, r, p, runs, kinds):
        for w, x in sorted(runs.items()):
            c = x['counts']; n = c.sum()
            assert n == FLOWS_STREAM
            rows.append(dict(pattern=p, dataset=ds, stream=r['stream'], windows=str(list(w)), purchases=len(w), labels=len(w) * N.LABELS, kinds=kinds(w), errors=num(c), weighted_error=num(c) / n,
                             recall=c[:, 0].sum() / (c[:, 0] + c[:, 2]).sum(), coverage=S70.coverage(w) if p == 'sudden' else np.nan, mean_exposure=float(np.mean(x['exposure'])),
                             **{f'delay {e}': delay(w, ev) for e, ev in EVENTS[p].items()}))
    for ds, v in RA.items():
        for r in v:
            K = kinds_of(r); add(ds, r, 'sudden', r['runs'], lambda w: K(w))
    for ds, v in RB.items():
        for r in v:
            for p, q in r['patterns'].items():
                add(ds, r, p, q['runs'], lambda w, q=q: '; '.join([k for k, z in q['plans'].items() if z == w] + (['offset'] if w and w in OFFSETS[len(w)] else [])))
    return pd.DataFrame(rows)


def kinds_of(r):
    def f(w):
        k = [p for p, z in r['plans'].items() if z == w]
        k += ['offset'] * bool(w and w in OFFSETS[len(w)]) + ['fixed schedule, shifted'] * (w in FIXED_OFFSETS) + ['random'] * (len(w) in r['random'] and w in r['random'][len(w)])
        return '; '.join(k)
    return f


def alignment(T):
    """Within each stream and number of purchases: Spearman correlation of the error with coverage and with actual exposure, over the offset and
    random schedules. Averaged over streams, then summarised over datasets. A stream where one side is constant has no correlation and is counted."""
    T = T[(T.pattern == 'sudden') & T.kinds.str.contains('offset|random|shifted')]; rows = []
    for n, g in T.groupby('purchases'):
        for x in ('coverage', 'mean_exposure'):
            c = {k: h[x].rank().corr(h.weighted_error.rank()) if h[x].nunique() > 1 and h.weighted_error.nunique() > 1 else np.nan for k, h in g.groupby(['dataset', 'stream'], sort=False)}
            c = pd.Series(c); by = c.groupby(level=0, sort=False).mean()
            rows.append(dict(purchases=n, against=x, median_of_datasets=by.median(), lowest=by.min(), highest=by.max(), streams=len(c), streams_without_a_value=int(c.isna().sum())))
    return pd.DataFrame(rows)


def delay_table(RA):
    """Error in the ten windows of an event, relative to frozen, by the windows from the arrival to the first purchase inside it. Offset and random
    schedules. Mean over schedules within a stream, then over streams, then the median over datasets. 'none' = no purchase inside the event."""
    rows = []
    for ds, v in RA.items():
        for r in v:
            for n in range(1, 6):
                for w in {*OFFSETS[n], *r['random'].get(n, []), *(FIXED_OFFSETS if n == 5 else [])}:
                    for e, ev in EVENTS['sudden'].items():
                        k = delay(w, ev); rows.append(dict(dataset=ds, stream=r['stream'], purchases=n, event=e, delay='none' if k is None else k, error=cost(r, w, ev) / (len(ev) * WIN), frozen=cost(r, (), ev) / (len(ev) * WIN)))
    T = pd.DataFrame(rows).groupby(['purchases', 'event', 'delay', 'dataset', 'stream'], sort=False)[['error', 'frozen']].mean().groupby(level=[0, 1, 2, 3], sort=False).mean()
    T['reduction'] = T.frozen - T.error; T = T.reset_index(); out = T.groupby(['purchases', 'event', 'delay'], sort=False).agg(datasets=('dataset', 'size'), median_error=('error', 'median'), median_reduction_against_frozen=('reduction', 'median')).reset_index()
    return out.assign(order=[99 if d == 'none' else d for d in out.delay]).sort_values(['event', 'purchases', 'order']).drop(columns='order').reset_index(drop=True)


def budget_curve(RA):
    """Mean error at 0 to 2,500 labels by kind of schedule, and the triggers at the labels they really bought."""
    rows = []
    def add(kind, labels, e, se=None):
        rows.append(dict(kind=kind, labels=labels, **{k: float(v) for k, v in e.items()}, median=med(e.values()), median_reduction_against_frozen=med(practical({k: frozen[k] - e[k] for k in e}, frozen).values()),
                         largest_sampling_error=max(se.values()) if se else np.nan))
    frozen = dataset_mean(stream_values(RA, lambda r: frac(cost(r, ())))); add('frozen', 0, frozen)
    for n in range(1, 6):
        L = n * N.LABELS; m = lambda f: dataset_mean(stream_values(RA, f)); add('mean of all offsets', L, m(lambda r: mean_num(r, OFFSETS[n])))
        if n > 1:
            se = {ds: float(np.sqrt(sum(random_error([cost(r, w) for w in r['random'][n]]) ** 2 for r in v)) / len(v)) for ds, v in RA.items()}
            add('mean of 20 random schedules', L, m(lambda r: mean_num(r, r['random'][n])), se)
        pool = lambda r: [*OFFSETS[n], *r['random'].get(n, [])]
        add('best schedule of each stream (hindsight)', L, m(lambda r: frac(min(cost(r, w) for w in pool(r))))); add('worst schedule of each stream (hindsight)', L, m(lambda r: frac(max(cost(r, w) for w in pool(r)))))
        add('matched schedule', L, m(lambda r: frac(cost(r, MATCHED[n]))))
    add('fixed schedule', 2_500, dataset_mean(stream_values(RA, lambda r: frac(cost(r, FIXED)))))
    for t in TRIGGERS:
        add(f'{t}, triggered (mean labels)', float(np.mean([r['saved'][f'{t}:triggered']['labels'] for v in RA.values() for r in v])), dataset_mean({ds: [e for _, e in v] for ds, v in trigger_view(RA, t).items()}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 70B tables
def alarm_in(fires, event, strict=False):
    """First alarm of an event. Strict: the window before the alarm must also lie inside the event."""
    return next((t for t in fires if t in event and (not strict or t - 1 in event)), None)


def detection_rows(RB):
    """One row per pattern, stream, event and trigger: alarm in the pattern and in its control under both rules."""
    rows = []
    for ds, v in RB.items():
        for r in v:
            for p, q in r['patterns'].items():
                for c, d in q['detection'].items():
                    if d is None:
                        continue
                    for e, ev in EVENTS[p].items():
                        a, b, sa, sb = (alarm_in(f, ev, z) for z in (False, True) for f in (d['fires'], d['control_fires']))
                        rows.append(dict(pattern=p, dataset=ds, stream=r['stream'], trigger=c, event=e, threshold_1=d['tau'] >= 1, alarm=a, control_alarm=b, pair=pair_name(a is not None, b is not None),
                                         delay=None if a is None else a - ev[0], strict_pair=pair_name(sa is not None, sb is not None), border_alarm=ev[0] in d['fires'], control_border_alarm=ev[0] in d['control_fires']))
    return pd.DataFrame(rows).astype({k: 'float' for k in ('alarm', 'control_alarm', 'delay')})


PAIRS = [pair_name(a, b) for a, b in ((True, True), (True, False), (False, True), (False, False))]


def detection_table(E):
    """Counts of events. `real` in the names of the pairs is the pattern, `control` the matched control."""
    rows = []
    for (p, c, e), g in E.groupby(['pattern', 'trigger', 'event'], sort=False):
        lead = lambda col: g.assign(v=(g[col] == PAIRS[1]).astype(int) - (g[col] == PAIRS[2]).astype(int)).groupby('dataset', sort=False).v.mean()
        rows.append(dict(pattern=p, trigger=c, event=e, events=len(g), **{k: int((g.pair == k).sum()) for k in PAIRS}, median_delay=g.delay.median(), **{f'strict: {k}': int((g.strict_pair == k).sum()) for k in PAIRS},
                         border_alarms=int(g.border_alarm.sum()), control_border_alarms=int(g.control_border_alarm.sum()), datasets_with_positive_lead=int((lead('pair') > 0).sum()),
                         datasets_with_positive_lead_strict=int((lead('strict_pair') > 0).sum()), events_with_threshold_1=int(g.threshold_1.sum())))
    return pd.DataFrame(rows)


def pattern_diff(RB, p, t, other):
    """other(record of the pattern, number of purchases) minus triggered, exact dataset means."""
    use = {ds: [r['patterns'][p] for r in v if r['patterns'][p]['detection'][t] is not None] for ds, v in RB.items()}; use = {ds: v for ds, v in use.items() if v}
    base = {ds: [other(q, len(q['plans'][f'{t}:triggered'])) for q in v] for ds, v in use.items()}
    d = {ds: [b - frac(cost(q, q['plans'][f'{t}:triggered'])) for b, q in zip(base[ds], use[ds])] for ds in use}
    return dataset_mean(d), dataset_mean(base), use


matched_in = lambda q, n: frac(cost(q, MATCHED[n] if n else ()))
offsets_in = lambda q, n: mean_num(q, OFFSETS[n]) if n else frac(cost(q, ()))


def pattern_tests(RB, labs):
    """Matched periodic minus triggered. T1: Holm over the two patterns. Six configurations: Holm over six within each pattern."""
    rows = {}
    for p in NEW:
        for t in TRIGGERS:
            d, base, use = pattern_diff(RB, p, t, matched_in); n = [len(q['plans'][f'{t}:triggered']) for v in use.values() for q in v]
            rows[p, t] = dict(effect_row(t, d, base, 'greater', labs), pattern=p, streams=len(n), streams_without_purchase=sum(k == 0 for k in n))
    T1 = holm_table([rows[p, 'T1'] for p in NEW]).assign(family='T1, two patterns')
    return pd.concat([T1, *(holm_table([rows[p, t] for t in CONFIGS]).assign(family=f'six configurations, {p}') for p in NEW)], ignore_index=True)


def pattern_against(RB):
    """Triggered against the offset mean, the fixed schedule and frozen, and the fixed schedule against frozen, with labels. No test."""
    rows = []
    for p in NEW:
        for t in TRIGGERS:
            for name, f, lab in (('mean of the offsets, equal labels', offsets_in, None), ('fixed schedule', lambda q, n: frac(cost(q, FIXED)), 2_500), ('frozen', lambda q, n: frac(cost(q, ())), 0)):
                d, base, use = pattern_diff(RB, p, t, f); rel = practical(d, base); L = float(np.mean([len(q['plans'][f'{t}:triggered']) * N.LABELS for v in use.values() for q in v]))
                rows.append(dict(pattern=p, policy=t, against=name, median_reduction=med(d.values()), median_relative_reduction=med(rel.values()), datasets_lower=sum(v > 0 for v in d.values()),
                                 datasets_equal=sum(v == 0 for v in d.values()), datasets_higher=sum(v < 0 for v in d.values()), labels=L, labels_against=L if lab is None else lab, **{k: float(v) for k, v in d.items()}))
        base = dataset_mean(stream_values(RB, lambda r: frac(cost(r['patterns'][p], ())))); d = dataset_mean(stream_values(RB, lambda r: frac(cost(r['patterns'][p], ()) - cost(r['patterns'][p], FIXED))))
        rows.append(dict(pattern=p, policy='fixed schedule', against='frozen', median_reduction=med(d.values()), median_relative_reduction=med(practical(d, base).values()), datasets_lower=sum(v > 0 for v in d.values()),
                         datasets_equal=sum(v == 0 for v in d.values()), datasets_higher=sum(v < 0 for v in d.values()), labels=2_500., labels_against=0, **{k: float(v) for k, v in d.items()}))
    return pd.DataFrame(rows)


def window_error(cs, sel):
    """Pooled weighted error and recall of several streams over the same windows."""
    c = np.sum([x[list(sel)].sum(0) for x in cs], axis=0)
    return (FN_COST * c[2] + FP_COST * c[1]) / c.sum(), c[0] / (c[0] + c[2])


def policy_counts(q, policy):
    return q['runs'][q['plans'][policy]]['counts']


def return_table(RB):
    """Recurring streams: error and recall in the first visit and in the return of each family."""
    rows = []
    for policy in ['frozen', 'fixed', *(f'{t}:triggered' for t in TRIGGERS)]:
        for ds, v in RB.items():
            qs = [r['patterns']['recurring'] for r in v if policy in r['patterns']['recurring']['plans']]
            if qs:
                e = {k: window_error([policy_counts(q, policy) for q in qs], ev) for k, ev in EVENTS['recurring'].items()}
                rows.append(dict(policy=policy, dataset=ds, **{f'error {k}': x[0] for k, x in e.items()}, **{f'recall {k}': x[1] for k, x in e.items()}, labels=float(np.mean([len(q['plans'][policy]) * N.LABELS for q in qs]))))
    return pd.DataFrame(rows)


def first_five(RA, RB):
    """All three patterns over the first five windows after the first arrival of each family: error by policy. Descriptive."""
    rows = []
    for p in D70.PATTERNS:
        for e, o in FIRST_FIVE[p].items():
            for policy in ['frozen', 'fixed', *(f'{t}:triggered' for t in TRIGGERS)]:
                by = {}
                for ds, v in (RA if p == 'sudden' else RB).items():
                    if p == 'sudden':
                        name = {'frozen': 'T1:frozen', 'fixed': 'T1:periodic_fixed'}.get(policy, policy); cs = [r['runs'][r['plans'][name]]['counts'] for r in v if name in r['plans']]
                    else:
                        cs = [policy_counts(r['patterns'][p], policy) for r in v if policy in r['patterns'][p]['plans']]
                    if cs:
                        by[ds] = window_error(cs, range(o, o + 5))
                rows.append(dict(pattern=p, family=e, policy=policy, windows=f'{o}-{o + 4}', median_error=med(x[0] for x in by.values()), median_recall=med(x[1] for x in by.values()), **{ds: x[0] for ds, x in by.items()}))
    return pd.DataFrame(rows)


def first_five_alarms(RB, R45, A48):
    """Alarms in the same first five windows, in the pattern and in its control (main rule). Sudden: the saved alarms of notebooks 45 and 48."""
    rows = []
    for p in D70.PATTERNS:
        for t in TRIGGERS:
            for e, o in FIRST_FIVE[p].items():
                pairs = []
                for ds, v in RB.items():
                    for k, r in enumerate(v):
                        cf = None if t == 'T1' else A48[ds][k]['configs'][t]
                        if cf is not None and not cf['defined']:
                            continue
                        if p != 'sudden':
                            d = r['patterns'][p]['detection'][t]; f, c = d['fires'], d['control_fires']
                        else:
                            f, c = (R45[ds][k]['trig']['T1']['fires'], R45[ds][k]['control']['T1']['fires']) if t == 'T1' else (cf['real']['fires'], cf['ctrl']['fires'])
                        pairs.append(pair_name(*(alarm_in(x, range(o, o + 5)) is not None for x in (f, c))))
                rows.append(dict(pattern=p, trigger=t, family=e, windows=f'{o}-{o + 4}', streams=len(pairs), **{x: pairs.count(x) for x in PAIRS}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 70C tables
def memory_test(RC, labs):
    """Sudden streams: newest only minus everything, two-sided."""
    d = dataset_mean(stream_values(RC, lambda r: frac(num(r['newest']['sudden']) - num(r['everything']['sudden'])))); base = dataset_mean(stream_values(RC, lambda r: frac(num(r['newest']['sudden']))))
    return pd.DataFrame([effect_row('newest only minus everything, sudden streams', d, base, 'two-sided', labs)]).drop(columns=['harm', 'meets_10_percent'])


def memory_returns(RC, RB):
    """Recurring streams, pooled over the five streams of a dataset: both arms and frozen, by period. No test."""
    rows = []
    for period, sel in {**BEFORE_LABELS, **OTHER_PERIODS}.items():
        for ds, v in RC.items():
            arms = {'everything': [r['everything']['recurring'] for r in v], 'newest': [r['newest']['recurring'] for r in v], 'frozen': [policy_counts(r['patterns']['recurring'], 'frozen') for r in RB[ds]]}
            x = {a: window_error(c, sel) for a, c in arms.items()}; drift = [t - N_QUIET for t in sel if t >= N_QUIET]
            rows.append(dict(period=period, windows=f'{sel[0]}-{sel[-1]}', dataset=ds, **{f'recall {a}': y[1] for a, y in x.items()}, recall_difference=x['everything'][1] - x['newest'][1], **{f'error {a}': y[0] for a, y in x.items()},
                             error_difference=x['newest'][0] - x['everything'][0], **{f'rows of the family in training, {a}': float(np.mean([np.array(r['known_new_rows']['recurring'][a])[drift].mean() for r in v])) for a in ('everything', 'newest')}))
    T = pd.DataFrame(rows); num_cols = [c for c in T if c not in ('period', 'windows', 'dataset')]
    S = T.groupby(['period', 'windows'], sort=False)[num_cols].median().reset_index().assign(dataset='median')
    count = T.groupby('period', sort=False).agg(datasets_recall_higher=('recall_difference', lambda x: int((x > 0).sum())), datasets_equal=('recall_difference', lambda x: int((x == 0).sum())), datasets_error_lower=('error_difference', lambda x: int((x > 0).sum())))
    return pd.concat([T, S], ignore_index=True)[list(T)], count.reset_index()


# ---------------------------------------------------------------- output for the recheck, and the readings
def purchase_rows(RA, RB):
    return pd.DataFrame([dict(pattern=p, dataset=ds, stream=r['stream'], windows=str(list(w)), purchase=k + 1, **b)
                         for R in (RA, RB) for ds, v in R.items() for r in v for p, runs in ([('sudden', r['runs'])] if 'runs' in r else [(p, q['runs']) for p, q in r['patterns'].items()])
                         for w, x in sorted(runs.items()) for k, b in enumerate(x['bought'])])


def window_rows(RA, RB, RC):
    rows = []
    def add(p, ds, s, memory, w, c):
        rows.append(pd.DataFrame(c, columns=['tp', 'fp', 'fn', 'tn']).assign(pattern=p, dataset=ds, stream=s, memory=memory, windows=str(list(w)), window=range(N_WIN)))
    for ds in RA:
        for a, b, c in zip(RA[ds], RB[ds], RC[ds]):
            for w, x in sorted(a['runs'].items()): add('sudden', ds, a['stream'], 'everything', w, x['counts'])
            for p, q in b['patterns'].items():
                for w, x in sorted(q['runs'].items()): add(p, ds, a['stream'], 'everything', w, x['counts'])
            for p, x in c['newest'].items(): add(p, ds, a['stream'], 'newest', FIXED, x)
    return pd.concat(rows, ignore_index=True)[['pattern', 'dataset', 'stream', 'memory', 'windows', 'window', 'tp', 'fp', 'fn', 'tn']]


def alarm_rows(RB):
    return pd.DataFrame([dict(pattern=p, dataset=ds, stream=r['stream'], trigger=c, window=t, score=d['scores'][t], threshold=d['tau'], alarm=t in d['fires'], purchase=t in d['purchases'], control_alarm=t in d['control_fires'])
                         for ds, v in RB.items() for r in v for p, q in r['patterns'].items() for c, d in q['detection'].items() if d is not None for t in range(N_WIN)])


def readings(T1, S, NS, B, C, MC):
    """The facts that the readings of PLAN_70 section 7 refer to."""
    t, up = T1.iloc[0], NS.groupby('windows', sort=False).higher_than_mean.sum()
    k = lambda w: int(up[str(list(w))])
    lower = lambda w: int((NS[NS.windows == str(list(w))].difference < 0).sum())
    return dict(A_T1_p=float(t.p), A_T1_better_than_offset_mean=bool(t.p < 0.05), A_T1_meets_10_percent=bool(t.meets_10_percent), A_T1_harm=bool(t.harm), A_configurations_p_holm_below_005=S.test[S.p_holm < 0.05].tolist(),
                A_9_19_above_offset_mean_in_datasets=k(MATCHED[2]), A_matched_5_above_offset_mean_in_datasets=k(MATCHED[5]), A_fixed_below_offset_mean_in_datasets=lower(FIXED),
                B_p_holm_below_005=[f'{x.pattern}: {x.test}' for x in B[B.p_holm < 0.05].itertuples()], B_harm=[f'{x.pattern}: {x.test}' for x in B[B.harm].itertuples()],
                C_p=float(C.iloc[0].p), C_recall_higher_with_everything_in_datasets={x.period: x.datasets_recall_higher for x in MC.itertuples() if x.period in BEFORE_LABELS})
