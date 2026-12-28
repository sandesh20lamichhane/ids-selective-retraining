"""run70.py <root> <plan>: runs the notebook's cells on synthetic data. plan: 'full', or how to stop this process:
int:P:n / kill:P:n = manual stop (KeyboardInterrupt) / SIGKILL in the middle of part P (A or B) after n finished parts.
After a manual stop, all cells are run again in the same process, as 'Run all' does."""
import json, os, signal, sys, threading, time
from src.paper2 import runner, main48 as Q, main49 as N, main70 as Z
if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal.default_int_handler)        # a shell in the background starts programs with SIGINT ignored
    root, plan = sys.argv[1], sys.argv[2].split(',')
    runner.RF_KW = N.RF_KW = Z.RF_KW = dict(n_estimators=8, max_depth=8, random_state=42, n_jobs=2); Q.N_RANDOM, Q.N_ORACLE_KNOWN = 20, 200
    import numpy as np, pandas as pd                      # the synthetic windows were shuffled with seed = window, not with the rule of notebook 42
    Z.D70.attack_positions = lambda s, t: np.flatnonzero(pd.DataFrame({'r': np.arange(2000)}).sample(frac=1.0, random_state=t).r.to_numpy() >= 1900)
    cells = []
    for c in json.load(open('/tmp/t70/app.ipynb'))['cells']:
        s = c['source'].replace("Path('/content/drive/MyDrive')", f"Path('{root}/MyDrive')").replace("(3288, 3200, 12, 11)", "(3288, 3200, active, saturated)")
        if c['cell_type'] == 'code': cells.append(s)
    ck = f'{root}/MyDrive/PhD_IDS_research/paper2_selective_retraining/results/70/checkpoints'; inside = {}
    def wrap(p, f):
        def g(*a, **k):
            inside[p] = time.time(); print(f'      [{p} started]', flush=True); r = f(*a, **k); inside.pop(p); return r
        return g
    Z.run_a, Z.run_b = wrap('A', Z.run_a), wrap('B', Z.run_b)
    def stopper(kind, p, n):
        while True:
            time.sleep(.02); m = len([f for f in os.listdir(ck) if f.endswith('.pkl')]) if os.path.isdir(ck) else 0; t = inside.get(p)
            if m >= int(n) and t and time.time() - t > 2:
                print(f'      [{kind} inside {p}, {m} parts finished, {time.time() - t:.1f}s into it]', flush=True)
                os.kill(os.getpid(), signal.SIGINT if kind == 'int' else signal.SIGKILL); return
    for p in plan + ['full']:
        if p != 'full': threading.Thread(target=stopper, args=p.split(':'), daemon=True).start()
        ns = {}
        try:
            for c in cells: exec(compile(c, 'cell', 'exec'), ns)
            print('NOTEBOOK FINISHED', flush=True); break
        except KeyboardInterrupt: print('      [stopped by hand; Run all again]', flush=True); inside.clear()
