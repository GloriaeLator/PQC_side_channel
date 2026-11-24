import numpy as np
D = "code/data/"
U = np.load(D+"U.npy").astype(np.int64)
T = np.load(D+"T.npy")
q = 3329
slope, intercept = np.load(D+"k1_fit.npy")
def norm(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
Tn = norm(T)

stuck = sorted(set([6,10,12,22,24,32,43,61] + [4,33,38,49,58]))
print("checking k1 zero-guess peak vs formula prediction for stuck base pairs b (iterations j=b and j=b+64):")
for b in stuck:
    for j in [b, b+64]:
        k1v = (U[:,2*j]+U[:,2*j+1]) % q
        v = norm(k1v.astype(np.float64)[:,None])
        rho = (v.T @ Tn)[0]
        peak_sample = int(np.abs(rho).argmax())
        peak_corr = float(rho[peak_sample])
        pred = slope*j+intercept
        print(f"b={b:2d} j={j:3d}: formula_pred={pred:7.2f}  empirical_peak={peak_sample:4d}  diff={peak_sample-pred:+6.2f}  corr={peak_corr:+.4f}")
