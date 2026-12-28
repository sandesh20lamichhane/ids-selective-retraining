import sys, pickle, json; sys.path.insert(0,'/tmp/ids-selective-retraining')
from pathlib import Path
import pandas as pd
P='MyDrive/PhD_IDS_research/paper2_selective_retraining/results/49'; a,b=Path('/tmp/t49/base')/P,Path('/tmp/t49/intr')/P
T=('seconds','seconds_forest','fit_s')
strip=lambda x: {k:strip(v) for k,v in x.items() if k not in T} if isinstance(x,dict) else x
names=sorted(f.name for f in (a/'checkpoints').glob('*.pkl')); assert len(names)==40 and names==sorted(f.name for f in (b/'checkpoints').glob('*.pkl'))
bad=[]
for f in names:
    x,y=[pickle.loads((r/'checkpoints'/f).read_bytes()) for r in (a,b)]; assert [x[k] for k in ('code','plan','sklearn')]==[y[k] for k in ('code','plan','sklearn')]
    if repr(strip(x['record']))!=repr(strip(y['record'])): bad.append(f)
print('identical stream records:',40-len(bad),'| different:',bad)
for f in sorted(p.name for p in a.glob('*.csv')):
    x,y=[pd.read_csv(r/f) for r in (a,b)]; x,y=[z.drop(columns='fit_s',errors='ignore') for z in (x,y)]; print(f,'identical' if x.equals(y) else 'DIFFERENT',x.shape)
m=[{k:v for k,v in json.loads((r/'49_meta.json').read_text()).items() if k!='seconds'} for r in (a,b)]; print('metadata identical:',m[0]==m[1]); print('leftover .tmp:',list((b/'checkpoints').glob('*.tmp')))
