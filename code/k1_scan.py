import numpy as np
from _paths import D
q=3329
U=np.load(D+"U.npy").astype(np.int64)
T=np.load(D+"T.npy")
def norm(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
Tn = norm(T)

n_iter = 128
peaks=[]
for j in range(n_iter):
    k1 = (U[:,2*j]+U[:,2*j+1]) % q    # fully public, zero guessing
    v = norm(k1.astype(np.float32)[:,None])
    rho = (v.T @ Tn)[0]
    s = int(np.abs(rho).argmax())
    peaks.append((j, s, float(rho[s])))

for j,s,c in peaks:
    print(j, s, round(c,4))
np.save(D+"k1_peaks.npy", np.array(peaks))
