"""run49.py <root> <plan>: runs the notebook's cells on synthetic data. plan: 'full', or how to stop this process:
int:n / kill:n = manual stop (KeyboardInterrupt) / SIGKILL in the middle of the stream after n finished ones.
After a manual stop, all cells are run again in the same process, as 'Run all' does."""
import json, os, signal, sys, threading, time
from src.paper2 import runner, main49 as N
if __name__ == '__main__':
    root, plan = sys.argv[1], sys.argv[2].split(',')
    runner.RF_KW = N.RF_KW = dict(n_estimators=8, max_depth=8, random_state=42, n_jobs=2)
    cells = []
    for c in json.load(open('/tmp/t49/app.ipynb'))['cells']:
        s = c['source'].replace("Path('/content/drive/MyDrive')", f"Path('{root}/MyDrive')")
        for a, b in (("assert (len(plans), n, active) == (40, 172, 12)", "assert len(plans) == 40"), ("assert EV.RF.sum() == 52", "assert len(EV) == 80")): s = s.replace(a, b)
        if c['cell_type'] == 'code': cells.append(s)
    ck = f'{root}/MyDrive/PhD_IDS_research/paper2_selective_retraining/results/49/checkpoints'; inside = {}; f0 = N.run_stream
    def wrapped(*a, **k):
        inside['t'] = time.time(); print('      [stream started]', flush=True); r = f0(*a, **k); inside.clear(); return r
    N.run_stream = wrapped
    def stopper(kind, n):
        while True:
            time.sleep(.02); m = len([f for f in os.listdir(ck) if f.endswith('.pkl')]) if os.path.isdir(ck) else 0; t = inside.get('t')
            if m >= int(n) and t and time.time() - t > 1.5:
                print(f'      [{kind}, {m} finished, {time.time() - t:.1f}s into the stream]', flush=True)
                os.kill(os.getpid(), signal.SIGINT if kind == 'int' else signal.SIGKILL); return
    for p in plan + ['full']:
        if p != 'full': threading.Thread(target=stopper, args=p.split(':'), daemon=True).start()
        ns = {}
        try:
            for c in cells: exec(compile(c, 'cell', 'exec'), ns)
            print('NOTEBOOK FINISHED', flush=True); break
        except KeyboardInterrupt: print('      [stopped by hand; Run all again]', flush=True); inside.clear()
