"""Independent recheck of notebook 46 from the saved per-stream tables (does not import src/).
Usage, from the repository root: python audit/46_recheck.py"""
import pandas as pd, numpy as np
from fractions import Fraction as Fr
from itertools import product
from scipy.stats import wilcoxon, rankdata
O=pd.read_csv('results/46/46_operational.csv'); T=pd.read_csv('results/46/46_tests.csv').set_index('test'); B=pd.read_csv('results/46/46_by_dataset.csv'); Q=pd.read_csv('results/45/45_per_stream_policy.csv')
Q=Q[Q.policy.isin(['T1:frozen','T1:triggered','T1:periodic'])]
def counts(d,prev):
    P=round(60000*prev);N=60000-P
    fn=d.all_miss_per_1k_attack*P/1000; fp=d.all_fa_per_10k_benign*N/1e4
    assert (abs(fn-fn.round())<1e-6).all() and (abs(fp-fp.round())<1e-6).all()
    d=d.assign(fn=fn.round().astype(int),fp=fp.round().astype(int))
    assert (abs((10*d.fn+d.fp)/60000-d.all_cost)<1e-12).all(); return d
q=counts(Q,.05)
def diffs(d,w,unit):
    out,base={},{}
    for k,g in d.groupby(unit,sort=False):
        a=g[g.policy=='T1:periodic'].set_index('stream');b=g[g.policy=='T1:triggered'].set_index('stream')
        assert set(a.index)==set(b.index) and (a.labels==b.labels.reindex(a.index)).all()
        c=lambda x:Fr(int((w*x.fn+x.fp).sum()),60000*len(x)); out[k]=c(a)-c(b);base[k]=c(a)
    return out,base
def test(v):
    z=[x for x in v if x]; r=rankdata([float(abs(x)) for x in z]); 
    u=sorted(set(abs(x) for x in z)); assert len(u)==len(z)
    W=sum(ri for ri,x in zip(r,z) if x>0); S=np.array([np.dot(s,r) for s in product((0,1),repeat=len(z))])
    g,l=(S>=W-1e-9).mean(),(S<=W+1e-9).mean(); sp=wilcoxon([float(x) for x in z],alternative='greater',mode='exact').pvalue
    assert abs(sp-g)<1e-12; return len(z),g,min(1,2*min(g,l))
def check(name,d,w=10,unit='dataset'):
    dd,b=diffs(d,w,unit); m,p,p2=test(list(dd.values())); t=T.loc[name]
    r=np.median([float(dd[k]/b[k]) if b[k] else 0 for k in dd])
    ok=(m==t.m and abs(p-t.p)<1e-12 and abs(p2-t.p_two_sided)<1e-12 and abs(r-t.practical_median_relative_reduction)<1e-9 and abs(np.median([float(x) for x in dd.values()])-t['median'])<1e-12)
    bb=B[B.analysis==name].set_index('dataset')
    ok2=all(str(dd[k])==str(bb.loc[k if unit=='dataset' else f's{k}','d_i_exact']) for k in dd)
    print(f'{name:32s} n{len(dd)} m{m} p={p:.6f} p2={p2:.6f} medrel={r:+.4f} tests match {ok} exact diffs match {ok2}')
check('R1 cost ratio 1:1',q,1);check('R2 cost ratio 100:1',q,100)
for n in ['R3_delay1','R4_delay3','R5_labels250','R6_labels1000']: check(n,counts(O[O.analysis==n],.05))
for n,p in [('R7 prevalence 2%',.02),('R7 prevalence 5%',.05),('R7 prevalence 10%',.1)]: check(n,counts(O[O.analysis==n],p))
u=counts(O[O.analysis=='R8 UNSW with TTL'],.05)
check('R8 UNSW with TTL (8 datasets)',pd.concat([u,q[q.dataset!='unsw_nb15_full']]))
check('R8 UNSW with TTL, streams',u,unit='stream')
c=counts(O[O.analysis=='R9 CIC-IoT-2023 flood'],.05);check('R9 CIC-IoT-2023 flood, streams',c,unit='stream')
# 5% matched rows equal nb45
a=O[O.analysis=='R7 prevalence 5%'].merge(q,on=['dataset','stream','policy']);print('R7 5% = nb45', len(a),(a.all_cost_x-a.all_cost_y).abs().max())
# frozen unchanged by delay / labels
for n in ['R3_delay1','R4_delay3','R5_labels250','R6_labels1000']:
    a=O[(O.analysis==n)&(O.policy=='T1:frozen')].merge(q,on=['dataset','stream','policy']); print(n,'frozen max |diff| rows vs nb45',round(float(((a.all_cost_x-a.all_cost_y).abs()*60000).max()),6))
t=O[O.policy=='T1:triggered']
q['analysis']='nb45'
print(pd.concat([t,q[q.policy=='T1:triggered']]).groupby('analysis').agg(streams=('labels','size'),bought=('labels',lambda x:(x>0).sum()),labels=('labels','mean'),purch=('retrains','sum'),quiet=('quiet_false_fires','sum'),ba=('all_bal_acc','mean')).round(3).to_string())
print(c[['stream','policy','all_cost','all_bal_acc','labels','fn','fp']].to_string()); print(u[['stream','policy','all_cost','all_bal_acc','labels','fn','fp']].to_string())
print(pd.concat([q,O]).groupby(['analysis','policy']).all_bal_acc.mean().unstack().round(4))
