"""Release test of audit/71_audit.py: altered copies must be caught. Usage: python audit/71_altered_copies.py <extra folder with real 45 rows and 48/checkpoints> <work folder>

Every case copies the repository, changes one thing, runs the audit and looks for a FAIL in the check that should notice it. The files of
notebook 46 in the copies are made up (its real checkpoints are only on Drive), so this test says nothing about the results of 46."""
import json, os, pickle, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; EXTRA, WORK = Path(sys.argv[1]), Path(sys.argv[2])


def table(f, change):
    T = pd.read_csv(f); change(T); T.to_csv(f, index=False)


def cell(f, col, value, **where):
    def g(T):
        m = pd.Series(True, index=T.index)
        for k, v in where.items(): m &= T[k] == v
        i = T.index[m][0]; T[col] = T[col].astype(object); T.loc[i, col] = value(T.loc[i, col]) if callable(value) else value
    return lambda r, x: table(r / 'results' / f, g)


def make46(r, x, broken=None):
    """Made-up checkpoints of notebook 46 that agree with 46_operational.csv."""
    O = pd.read_csv(r / 'results/46/46_operational.csv'); names = {'R3_delay1': 1, 'R4_delay3': 3, 'R5_labels250': 0, 'R6_labels1000': 0, 'R7 prevalence 2%': 0, 'R7 prevalence 10%': 0, 'R8 UNSW with TTL': 0, 'R9 CIC-IoT-2023 flood': 0}
    folder = {'R7 prevalence 2%': 'R7_prev02', 'R7 prevalence 10%': 'R7_prev10', 'R8 UNSW with TTL': 'R8_unsw_ttl', 'R9 CIC-IoT-2023 flood': 'R9_cic_iot'}; done = False
    for t in O[(O.policy == 'T1:triggered') & O.analysis.isin(names)].itertuples():
        n, d = int(t.retrains), names[t.analysis]; buy = [3 + 2 * k for k in range(n)]; per = sorted({round((j + 1) * 30 / (n + 1)) - 1 for j in range(n)}); size = {'R5_labels250': 250, 'R6_labels1000': 1000}.get(t.analysis, 500)
        rec = dict(policies={'T1:triggered': dict(retrain_windows=[w + d for w in buy]), 'T1:periodic': dict(retrain_windows=[w + d for w in per])}, settings=dict(delay=d, per_retrain=size), trig=dict(purchases=list(buy), fires=list(buy)))
        if broken and not done and d and n: broken(rec); done = True
        f = x / '46' / 'checkpoints' / folder.get(t.analysis, t.analysis); f.mkdir(parents=True, exist_ok=True); (f / f'{t.dataset}_{t.stream}.pkl').write_bytes(pickle.dumps(rec))


def shift(rec): rec['trig']['purchases'][0] += 1
def shift_periodic(rec): rec['policies']['T1:periodic']['retrain_windows'][0] -= 1
def too_late(rec): rec['trig']['purchases'][-1] = rec['trig']['fires'][-1] = 28; rec['policies']['T1:triggered']['retrain_windows'][-1] = 28 + rec['settings']['delay']


def one_more_miss(r, x):
    def g(T):
        i = T.index[(T.dataset == 'kitsune') & (T.stream == 1) & (T.policy == 'T1:triggered')][0]
        for k, n in dict(all=60_000, drift=40_000, noonset=56_000).items(): T.loc[i, f'{k}_num'] += 10; T.loc[i, f'{k}_cost'] += 10 / n; T.loc[i, f'{k}_miss_per_1k_attack'] += 1e3 / (n * .05); T.loc[i, f'{k}_recall'] -= 1 / (n * .05); T.loc[i, f'{k}_bal_acc'] -= .5 / (n * .05); T.loc[i, f'{k}_cost_1_1'] += 1 / n; T.loc[i, f'{k}_cost_100_1'] += 100 / n
    table(r / 'results/45/45_per_stream_policy.csv', g)
def counts70(r, x):
    def g(T): i = T.index[(T.pattern == 'sudden') & (T.windows == '[14]') & (T.window == 20)][3]; T.loc[i, 'fn'] += 1; T.loc[i, 'tp'] -= 1
    table(r / 'results/70/70_window_counts.csv.gz', g)
def scores70(r, x):
    def g(T): i = T.index[T.purchase][0]; T.loc[i, 'purchase'] = False; T.loc[i + 1, 'purchase'] = True
    table(r / 'results/70/70B_scores.csv.gz', g)
def text(f, a, b): return lambda r, x: (r / f).write_text((r / f).read_text().replace(a, b, 1))
def event(r, x): table(x / '45/45_diag_event_rows.csv', lambda T: T.__setitem__('detected', [not v if i == 1 else v for i, v in enumerate(T.detected)]))
def new_table(r, x): pd.DataFrame([dict(test='new', p=.03125, p_two_sided=.046875)]).to_csv(r / 'results/49/49_extra.csv', index=False)
def meta(r, x): f = r / 'results/70/70_meta.json'; m = json.loads(f.read_text()); m['plan_sha256'] = m['plan_sha256'][::-1]; f.write_text(json.dumps(m))
def swap_p(T): i, j = T.index[T.test == 'KS_R0'][0], T.index[T.test == 'C2ST_R1'][0]; T.loc[[i, j], 'p'] = T.loc[[j, i], 'p'].to_numpy()

EXPECTED = ['originals of all copies', 'recheck of notebook 47: tables per feature']  # in the unchanged copy: files that this test does not provide
CASES = {  # name: (change, text that must be in a failed check)
    'nothing changed': (lambda r, x: None, None),
    'one more miss in a run of 45, in all its fields': (one_more_miss, 'notebook 45'), 'the same miss is noticed against 49': (one_more_miss, '45 and 49'),
    'H1 p-value of 45': (cell('45/45_tests.csv', 'p', .703125, test='H1 periodic(T1) - triggered(T1)'), 'notebook 45'), 'Holm value of S5': (cell('45/45_tests.csv', 'p_holm', .9, test='S5 periodic(T2) - triggered(T2)'), 'Holm values'),
    'S1 effect without the margin shift': (cell('45/45_tests.csv', 'median', lambda v: v + .01, test='S1 non-inferiority BA(triggered) - BA(full) + 0.01'), 'notebook 45'),
    'random-time window of 45': (cell('45/45_per_stream_policy.csv', 'retrain_windows', '[0]', policy='T1:random_time', dataset='ton_iot_full', retrains=1), 'notebook 45'),
    'one detected event of 45': (event, 'notebook 45'), 'p-value of 46': (cell('46/46_tests.csv', 'p', .5, test='R1 cost ratio 1:1'), 'notebook 46'), 'labels of a run of 46': (cell('46/46_operational.csv', 'labels', lambda v: v + 500, policy='T1:periodic'), '46: labels'),
    'purchase window of 46 against its retraining window': (lambda r, x: make46(r, x, shift), '46, triggered'), 'periodic window of 46': (lambda r, x: make46(r, x, shift_periodic), '46, periodic'), 'purchase of 46 after the deadline': (lambda r, x: make46(r, x, too_late), 'at most 28'),
    'score of 47': (cell('47/47_windows.csv', 'score_used_by_t1', lambda v: v + 1e-6, dataset='kitsune', window=3), '47 and 70B'), 'recall of 47': (cell('47/47_windows.csv', 'frozen_recall', lambda v: v - .01, dataset='kitsune', window=3), 'recall of the frozen'),
    'Holm value of 48B': (cell('48/48B_lead_tests.csv', 'p_holm', .5, test='C2ST_R1'), 'Holm values'), 'two p-values of 48B exchanged': (lambda r, x: table(r / 'results/48/48B_lead_tests.csv', swap_p), 'saved dataset differences'), 'labels of 48B': (cell('48/48B_policies.csv', 'labels', 2000, policy='C2ST_R1:periodic', labels=1000), 'at most five purchases'),
    'one false alarm in a random forest run of 49': (cell('49/49_policies.csv', 'all_cost', lambda v: v + 1 / 60_000, classifier='random forest', policy='C2ST_R1:triggered'), '48 and 49'), 'a p-value that six values cannot give': (cell('70/70B_tests.csv', 'p', .7, test='KS_R0'), 'a value that its nonzero'),
    'one count of 70': (counts70, 'notebook 70'), 'one purchase of 70B': (scores70, 'notebook 70'), 'saved plan hash of 70': (meta, '70: the released notebook'), 'a new table with p-values': (new_table, 'is in the ledger'),
    'an edited frozen plan': (text('design/PLAN_49.md', 'the', 'The'), '49: the plan is unchanged'), 'an edited pre-registration': (text('preregistration/PREREG_45.md', 'None yet', 'None'), '45: the plan is unchanged'), 'edited frozen code': (text('src/paper2/triggers.py', 'n_perm=200', 'n_perm=201'), 'unchanged since notebook 45'),
}


def run(item):
    k, (name, (change, want)) = item; r, x = WORK / f'{k:02d}' / 'repo', WORK / f'{k:02d}' / 'extra'; shutil.rmtree(r.parent, ignore_errors=True); shutil.copytree(ROOT, r, ignore=shutil.ignore_patterns('__pycache__')); x.mkdir()
    shutil.copytree(EXTRA / '45', x / '45'); (x / '48').mkdir(); os.symlink((EXTRA / '48' / 'checkpoints').resolve(), x / '48' / 'checkpoints'); make46(r, x); change(r, x)
    p = subprocess.run([sys.executable, '-I', '-W', 'ignore', str(r / 'audit' / '71_audit.py'), '--extra', str(x), '--out', str(r.parent / 'out')], capture_output=True, text=True); out = p.stdout.splitlines(); fails = [l for l in out if l.startswith('FAIL')]
    good = (p.returncode == 0 and not fails and sorted(l[12:].split('  [')[0] for l in out if l.startswith('UNAVAILABLE')) == EXPECTED) if want is None else p.returncode != 0 and (any(want in l for l in fails)); shutil.rmtree(r.parent)
    return good, name, [l[12:90] for l in fails] or p.stderr[-300:]


if __name__ == '__main__':
    WORK.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool: res = list(pool.map(run, ((k, c) for k, c in enumerate(CASES.items()) if len(sys.argv) < 4 or sys.argv[3] in c[0])))
    for good, name, d in res: print('caught  ' if good and d else 'ok      ' if good else 'MISSED  ', name, '|', d)
    bad = sum(not g for g, *_ in res); print(f'{len(res) - bad} of {len(res)} cases as expected'); sys.exit(bad > 0)
