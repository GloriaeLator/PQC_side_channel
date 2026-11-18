# Measure per-trace integer-sample jitter vs the mean trace (mean-subtracted dot).
import numpy as np, time
from _paths import D
T=np.load(D+"T.npy").astype(np.float64)
n,L=T.shape
ref=T.mean(0); ref=ref-ref.mean()
W=8
# mean-subtract each trace once
Tc=T-T.mean(1,keepdims=True)
# to allow shifting without wraparound artifacts dominating, use a central window
core=slice(W, L-W)
best=np.full(n,-1e30); bestd=np.zeros(n,dtype=int)
t0=time.time()
for d in range(-W,W+1):
    shifted=np.roll(ref,d)[core]
    sc=Tc[:,core]@shifted
    m=sc>best; best[m]=sc[m]; bestd[m]=d
print("jitter shift histogram (sample units):")
vals,cnts=np.unique(bestd,return_counts=True)
for v,c in zip(vals,cnts): print(f"  {v:+d}: {c:6d}  ({100*c/n:5.1f}%)")
print("std of shift:",round(float(bestd.std()),3),"  frac nonzero:",round(float((bestd!=0).mean()),3))
print("t",round(time.time()-t0,1))
np.save(D+"jitter_shifts.npy",bestd)
