import numpy as np
from _paths import D
peaks = np.load(D+"u_peaks.npy")
idx = peaks[:,0]; s = peaks[:,1]; c=peaks[:,2]
# restrict to early part where phase1 (loading) should be, sample<600 roughly, to avoid picking up phase2/3 ghosts
mask = s<300
idx2,s2 = idx[mask], s[mask]
best=None
for slope100 in range(150,250):
    slope=slope100/100.0
    intercepts = s2-slope*idx2
    med=np.median(intercepts)
    resid=np.abs(intercepts-med)
    inliers=(resid<2.0).sum()
    if best is None or inliers>best[0]:
        best=(inliers,slope,med)
print("coarse best:",best)
inlier_mask = np.abs((s2-best[1]*idx2)-best[2])<2.0
A=np.vstack([idx2[inlier_mask],np.ones(inlier_mask.sum())]).T
sol,*_=np.linalg.lstsq(A,s2[inlier_mask],rcond=None)
print("refined slope,intercept:",sol,"ninliers",inlier_mask.sum(),"/",mask.sum())
slope,intercept=sol
resid_all = s2-(slope*idx2+intercept)
print("outlier idx (resid>3):", idx2[np.abs(resid_all)>3].astype(int).tolist()[:40])
np.save(D+"u_fit.npy", np.array([slope,intercept]))
