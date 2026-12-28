"""run48.py <root> <plan>: runs the notebook's cells on synthetic data. plan: 'full', or how to stop this process:
int:A:n / kill:A:n = manual stop (KeyboardInterrupt) / SIGKILL in the middle of the stream after n finished ones in part A or B.
After a manual stop, all cells are run again in the same process, as 'Run all' does."""
import json, os, signal, sys, threading, time
from src.paper2 import runner, main48 as Q
if __name__ == '__main__':
    root, plan = sys.argv[1], sys.argv[2].split(',')
    runner.RF_KW=dict(n_estimators=8,max_depth=8,random_state=42,n_jobs=2); Q.N_RANDOM=20; Q.N_ORACLE_KNOWN=200; Q.JOBS=2
    cells=[c['source'].replace("Path('/content/drive/MyDrive')",f"Path('{root}/MyDrive')").replace("assert pairs == {'neither': 64, 'both': 15, 'real only': 1}","assert sum(pairs.values()) == 80")
           for c in json.load(open('/tmp/t48/app.ipynb'))['cells'] if c['cell_type']=='code']
    ck=f'{root}/MyDrive/PhD_IDS_research/paper2_selective_retraining/results/48/checkpoints'; inside={}
    def wrap(part,f):
        def g(*a,**k):
            inside[part]=time.time(); print(f'      [{part} stream started]',flush=True); r=f(*a,**k); inside.pop(part); return r
        return g
    Q.run_a, Q.run_b = wrap('A',Q.run_a), wrap('B',Q.run_b)
    def stopper(kind,part,n):
        delay={'A':12,'B':1.0}[part]
        while True:
            time.sleep(.05); m=len([f for f in os.listdir(ck) if f.startswith(part+'_') and f.endswith('.pkl')]) if os.path.isdir(ck) else 0; t=inside.get(part)
            if m>=int(n) and t and time.time()-t>delay:
                print(f'      [{kind} inside {part}, {m} finished, {time.time()-t:.1f}s into the stream]',flush=True)
                os.kill(os.getpid(), signal.SIGINT if kind=='int' else signal.SIGKILL); return
    for p in plan + ['full']:
        if p!='full': threading.Thread(target=stopper,args=p.split(':'),daemon=True).start()
        ns={}
        try:
            for c in cells: exec(compile(c,'cell','exec'),ns)
            print('NOTEBOOK FINISHED',flush=True); break
        except KeyboardInterrupt: print('      [stopped by hand; Run all again]',flush=True); inside.clear()
