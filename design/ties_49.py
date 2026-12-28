"""Synthetic check for PLAN_49, section 4: rows whose forest probability is within rounding of 0.5, and the order of the trees.

No real data. Run: python design/ties_49.py
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier as RF
# near-tie vectors: how often does tree order decide the class, and do copies move together?
found=0;flip=0;worst=0;out=0
for seed in range(60):
    r=np.random.default_rng(seed)
    d = lambda n, s: (r.random((n,12))<np.r_[np.full(4,.3+s),np.full(8,.4)]).astype(np.float32)
    X = np.r_[d(3000, 0), d(3000, .15)]; y = np.r_[np.zeros(3000),np.ones(3000)].astype(int)
    T=np.unique(d(60000,.07),axis=0,return_counts=True)
    m=RF(n_estimators=100,max_depth=12,random_state=seed,n_jobs=2).fit(X,y)
    A=np.array([e.predict_proba(T[0]) for e in m.estimators_])
    def lab(o):
        s=np.zeros(A.shape[1:]); 
        for i in o: s+=A[i]
        return (s/100).argmax(1),s[:,1]/100
    l0,p=lab(range(100)); near=np.abs(p-.5)<1e-9
    F=np.zeros(len(l0),bool)
    for _ in range(20): F|=lab(r.permutation(100))[0]!=l0
    found+=near.sum();flip+=(F&near).sum();out+=(F&~near).sum()
    if F.any(): worst=max(worst,T[1][F].max())
print('distinct near-tie vectors',found,'change with tree order',flip,'outside near ties',out,'copies of one such vector in 60,000 rows, max',worst)
