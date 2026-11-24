import numpy as np
D = "code/data/"
U = np.load(D+"U.npy").astype(np.int64)
T = np.load(D+"T.npy")
q = 3329
slope, intercept = np.load(D+"k1_fit.npy")
def norm(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
Tn = norm(T)

k0_weak = [6,10,12,22,24,32,43,61]
W = 20
for b in k0_weak:
    for j in [b, b+64]:
        k1v = (U[:,2*j]+U[:,2*j+1]) % q
        v = norm(k1v.astype(np.float64)[:,None])
        rho_full = (v.T @ Tn)[0]
        pred = int(round(slope*j+intercept))
        lo, hi = max(0,pred-W), min(1500,pred+W+1)
        local = rho_full[lo:hi]
        local_best_off = int(np.abs(local).argmax())
        local_best_sample = lo+local_best_off
        local_best_corr = float(local[local_best_off])
        corr_at_pred = float(rho_full[pred])
        global_best = int(np.abs(rho_full).argmax())
        print(f"b={b:2d} j={j:3d} pred={pred:4d}: corr@pred={corr_at_pred:+.4f}  local_best(@{local_best_sample})={local_best_corr:+.4f}  global_best(@{global_best})={rho_full[global_best]:+.4f}")
