"""Synthetic check for PLAN_48 section 3: the family-swap bound holds for the biased MMD, not always for the unbiased one."""
import numpy as np
rng=np.random.default_rng(0); K=lambda a,b:np.exp(-((a[:,None]-b[None])**2).sum(-1)/2)
def V(a,b): return np.sqrt(max(0,K(a,a).mean()-2*K(a,b).mean()+K(b,b).mean()))
def U(a,b):
    n,m=len(a),len(b); return (K(a,a).sum()-n)/(n*(n-1))-2*K(a,b).mean()+(K(b,b).sum()-m)/(m*(m-1))
bv=bu=0;N=3000;worst=0
for _ in range(N):
    R=rng.normal(size=(60,2));B=rng.normal(size=(38,2))*1.0;s=rng.normal(size=(2,2));n=rng.normal(size=(2,2))+rng.choice([0,.2])
    W,C=np.vstack([B,n]),np.vstack([B,s]);p=2/40
    worst=max(worst,abs(V(R,W)-V(R,C))-p*V(n,s)); bv+=abs(V(R,W)-V(R,C))>p*V(n,s)+1e-12
    f=lambda x:np.sqrt(max(0,x)); bu+=abs(f(U(R,W))-f(U(R,C)))>p*f(U(n,s))+1e-12
print('biased violations',bv,'max excess',worst,'unbiased violations',bu,'of',N)
