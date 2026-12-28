import sys, pickle, json; sys.path.insert(0,'/tmp/ids-selective-retraining')
from pathlib import Path
import pandas as pd
P='MyDrive/PhD_IDS_research/paper2_selective_retraining/results/48'; a,b=Path('/tmp/t48/base')/P,Path('/tmp/t48/intr')/P
def strip(x): return {k:strip(v) for k,v in x.items() if k not in ('cost','seconds','fit_s')} if isinstance(x,dict) else x
n={'A':0,'B':0}; bad=[]
names=sorted(f.name for f in (a/'checkpoints').glob('*.pkl')); assert names==sorted(f.name for f in (b/'checkpoints').glob('*.pkl'))
for f in names:
    x,y=[pickle.loads((r/'checkpoints'/f).read_bytes()) for r in (a,b)]
    assert (x['code'],x['plan'])==(y['code'],y['plan'])
    same=repr(strip(x['record']))==repr(strip(y['record'])); n[f[0]]+=same; bad+=[] if same else [f]
print('identical stream records:',n,'| different:',bad)
for f in sorted(p.name for p in a.glob('*.csv')): print(f, 'timing file, not compared' if f=='48A_cost.csv' else 'identical' if (a/f).read_bytes()==(b/f).read_bytes() else 'DIFFERENT', pd.read_csv(a/f).shape)
m=[{k:v for k,v in json.loads((r/'48_meta.json').read_text()).items() if not k.startswith('seconds')} for r in (a,b)]; print('metadata identical:',m[0]==m[1]); print('leftover .tmp:',list((b/'checkpoints').glob('*.tmp')))
E=pd.read_csv(a/'48A_events.csv'); T=pd.read_csv(a/'48A_threshold_free_by_dataset.csv'); d=E[(E.config!='T1')&E.defined].groupby(['config','dataset']).higher.mean()
print('threshold-free recomputed from events, largest difference:', max(abs(d[r.config,r.dataset]-r.real_above_control) for r in T.itertuples()), len(T))
for f in ('48A_lead_tests.csv','48B_lead_tests.csv'):
    t=pd.read_csv(a/f); p=sorted(t.p); run=0; h={}
    for k,x in enumerate(p): run=max(run,min(1,(6-k)*x)); h[x]=run if x not in h else h[x]
    print(f,'Holm recomputed ok:', all(abs(t.p_holm[i]-h[t.p[i]])<1e-12 or t.p_holm[i]>=h[t.p[i]] for i in range(6)), t[['test','m','p','p_holm','lower_bound_this_step']].round(4).values.tolist())
