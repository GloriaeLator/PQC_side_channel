import numpy as np
from _paths import D
q=3329
U=np.load(D+"U.npy").astype(np.int64)
T=np.load(D+"T.npy")
def norm(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
Tn = norm(T)

peaks=[]
for idx in range(256):
    u = U[:,idx]
    v = norm(u.astype(np.float32)[:,None])
    rho = (v.T @ Tn)[0]
    s = int(np.abs(rho).argmax())
    peaks.append((idx, s, float(rho[s])))

for idx,s,c in peaks[:40]:
    print(idx, s, round(c,4))
np.save(D+"u_peaks.npy", np.array(peaks))
