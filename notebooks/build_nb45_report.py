"""Builds notebooks/45_main_report.ipynb: reporting step for notebook 45 (PREREG_45 addendum 1). No model is fitted.

Usage: python build_nb45_report.py out.ipynb <code commit>
"""
import json, sys
CODE_COMMIT = sys.argv[2]
assert len(CODE_COMMIT) == 40
PREREG_COMMIT = 'd4d05f2d37a949fb6007e3377489e407a69835e6'
cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Notebook 45 report (reporting only; PREREG_45 addendum 1)

Run this **after** notebook 45 has finished. It reads the saved stream checkpoints in `results/45/checkpoints` and
fits no model. It changes no test or decision rule: the tests are the frozen ones, and the notebook asserts that its
p-values equal notebook 45's. It adds the counts, dataset-level values and ranges that PREREG_45 sections 3-5a
ask to be reported (see `preregistration/PREREG_45_addendum_1.md`). Runtime: a few minutes.

Output: `paper2_selective_retraining/results/45/report/`.
''')

code(r'''
import sys, json, pickle, subprocess
from pathlib import Path
from fractions import Fraction
import numpy as np, pandas as pd
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except Exception:
    pass
# ---- Drive paths: the only place to change them. ----
MYDRIVE = Path('/content/drive/MyDrive')
P2 = MYDRIVE / 'PhD_IDS_research' / 'paper2_selective_retraining'
RES = P2 / 'results' / '45'; CK = RES / 'checkpoints'; OUT = RES / 'report'; OUT.mkdir(parents=True, exist_ok=True)
CODE_COMMIT = "''' + CODE_COMMIT + r'''"
PREREG_COMMIT = "''' + PREREG_COMMIT + r'''"
REPO = Path('/content/ids-selective-retraining') if Path('/content').exists() else Path('/tmp/ids-selective-retraining')
if not REPO.exists():
    subprocess.run(['git', 'clone', '-q', 'https://github.com/sandesh20lamichhane/ids-selective-retraining', str(REPO)], check=True)
subprocess.run(['git', '-C', str(REPO), 'fetch', '-q', 'origin'], check=True)
subprocess.run(['git', '-C', str(REPO), 'checkout', '-q', CODE_COMMIT], check=True)
FROZEN = ['preregistration/PREREG_45.md', 'src/paper2/runner.py', 'src/paper2/triggers.py', 'src/paper2/stats.py',
          'src/paper2/main45.py']
diff = subprocess.run(['git', '-C', str(REPO), 'diff', '--stat', PREREG_COMMIT, CODE_COMMIT, '--'] + FROZEN[:4],
                      capture_output=True, text=True, check=True).stdout
assert diff.strip() == '', 'frozen files changed:\n' + diff
diff = subprocess.run(['git', '-C', str(REPO), 'diff', '--stat', 'bd38e6d18089a5778fe470d83dd2418744413220', CODE_COMMIT, '--',
                       'src/paper2/main45.py'], capture_output=True, text=True, check=True).stdout
assert diff.strip() == '', 'notebook 45 analysis code changed:\n' + diff
for t in ('test_stats.py', 'test_report45.py'):
    r = subprocess.run([sys.executable, str(REPO / 'tests' / t)], capture_output=True, text=True)
    print(r.stdout); assert r.returncode == 0, r.stderr
sys.path.insert(0, str(REPO))
from src.paper2 import main45 as M, report45 as RP
meta45 = json.loads((RES / '45_meta.json').read_text())
print('notebook 45 ran with code', meta45['code_commit'][:7], '| pre-registration', meta45['prereg_commit'][:7])
assert meta45['prereg_commit'] == PREREG_COMMIT
''')

code(r'''
R = {ds: [pickle.loads((CK / f'{ds}_{s}.pkl').read_bytes()) for s in range(M.N_STREAMS)] for ds, *_ in M.PRIMARY}
LABS = {ds: lab for ds, _, lab, _ in M.PRIMARY}
print('loaded', sum(len(v) for v in R.values()), 'stream records')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
T, H1, RNG, S2L = RP.primary_report(R, LABS)
T.to_csv(OUT / '45r_tests.csv', index=False); H1.to_csv(OUT / '45r_h1_by_dataset.csv', index=False)
S2L.to_csv(OUT / '45r_s2_labels.csv', index=False)
print(T[['test', 'alternative', 'n', 'm', 'zeros', 'missing', 'p', 'p_two_sided', 'p_floor', 'p_holm', 'median', 'min', 'max',
         'hl', 'ci_low', 'ci_high', 'ci_reference_coverage']].to_string(index=False))
print('\nH1 by dataset:'); print(H1.to_string(index=False)); print('range:', {k: round(float(v), 6) for k, v in RNG.items()})
print('\nS2 labels used and unused budget (mean per stream):'); print(S2L.to_string(index=False))
''')

code(r'''
D1 = {r.dataset: Fraction(r.d_i_exact) for r in H1.itertuples()}
SEN, LOLO = RP.sensitivity_report(R, LABS, D1); SEN.to_csv(OUT / '45r_sensitivity.csv', index=False)
print(SEN[['test', 'n', 'm', 'zeros', 'missing', 'p', 'p_floor', 'median', 'min', 'max', 'note']].to_string(index=False))
print('leave-one-lab-out medians of d_i:', {k: round(v, 6) for k, v in LOLO.items()})
BYDS, OVER = RP.operational_report(R)
BYDS.to_csv(OUT / '45r_operational_by_dataset.csv', index=False); OVER.to_csv(OUT / '45r_operational_over_datasets.csv', index=False)
print(OVER.round(4).to_string(index=False))
''')

code(r'''
DG = RP.diagnostics_report(R)
for k, v in DG.items():
    v.to_csv(OUT / f'45r_diag_{k}.csv', index=False)
print('Median and range over datasets:'); print(DG['over_datasets'].round(4).to_string(index=False))
print('\nDescriptive tests:'); print(DG['tests'][['test', 'n', 'm', 'zeros', 'missing', 'p', 'p_floor', 'median', 'min', 'max',
                                                'undefined_streams', 'unavailable_datasets']].to_string(index=False))
print('\nControls by dataset:'); print(DG['dataset_controls'].to_string(index=False))
print('Controls estimate how often a trigger fires without a novel family; they do not show which detections the novel family caused.')
(OUT / '45r_meta.json').write_text(json.dumps(dict(code_commit=CODE_COMMIT, prereg_commit=PREREG_COMMIT,
                                                   nb45_code_commit=meta45['code_commit']), indent=1))
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3'),
          language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
open(sys.argv[1], 'w').write(json.dumps(nb, indent=1))
