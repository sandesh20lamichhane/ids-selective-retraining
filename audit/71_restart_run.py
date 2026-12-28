"""run71.py <root> <plan>: the notebook's cells on synthetic data. plan: comma list of int:N:secs / kill:N:secs = manual stop / SIGKILL secs into the work after N finished checkpoints; then full."""
import json, os, signal, sys, threading, time
sys.path.insert(0, '/tmp/ids-selective-retraining')
if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal.default_int_handler); root, plan = sys.argv[1], sys.argv[2].split(',')
    cells = [c['source'].replace("Path('/content/drive/MyDrive')", f"Path('{root}/MyDrive')").replace("['--extra', str(RESULTS)]", "['--extra', '/tmp/t71/extra']") for c in json.load(open('/tmp/t71/app.ipynb'))['cells'] if c['cell_type'] == 'code']
    ck = f'{root}/MyDrive/PhD_IDS_research/paper2_selective_retraining/results/71/checkpoints'
    num = lambda: len([f for f in os.listdir(ck) if f.endswith('.pkl')]) if os.path.isdir(ck) else 0
    def stopper(kind, n, secs):
        while num() < int(n): time.sleep(.05)
        time.sleep(float(secs)); print(f'      [{kind}, {num()} checkpoints]', flush=True); os.kill(os.getpid(), signal.SIGINT if kind == 'int' else signal.SIGKILL)
    for p in plan + ['full']:
        if p != 'full': threading.Thread(target=stopper, args=p.split(':'), daemon=True).start()
        ns = {}
        try:
            for k, c in enumerate(cells):
                exec(compile(c, f'cell{k}', 'exec'), ns)
                if k == 0:
                    from src.paper2 import runner; runner.RF_KW.update(n_estimators=8, max_depth=8, n_jobs=4)
            print('NOTEBOOK FINISHED', flush=True); break
        except KeyboardInterrupt: print('      [stopped by hand; Run all again]', flush=True)
