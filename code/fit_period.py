import numpy as np
from _paths import D
peaks = np.load(D+"k1_peaks.npy")  # j, sample, corr
j = peaks[:,0]; s = peaks[:,1]; c = peaks[:,2]

# robust fit: RANSAC-ish. Try slope candidates near 4, find intercept via median, count inliers.
best=None
for slope100 in range(350,450):  # slope*100
    slope = slope100/100.0
    intercepts = s - slope*j
    med = np.median(intercepts)
    resid = np.abs(intercepts-med)
    inliers = (resid<2.5).sum()
    if best is None or inliers>best[0]:
        best=(inliers, slope, med)
print("best fit:", best)
inliers_mask = np.abs((s-best[1]*j)-best[2])<2.5
print("num inliers", inliers_mask.sum(), "/", len(j))
# refine with least squares on inliers only
A = np.vstack([j[inliers_mask], np.ones(inliers_mask.sum())]).T
sol, *_ = np.linalg.lstsq(A, s[inliers_mask], rcond=None)
print("refined slope, intercept:", sol)
slope, intercept = sol
pred = slope*j+intercept
resid = s-pred
print("residual stats on all:", resid.min(), resid.max(), np.abs(resid).mean())
# show outliers
out_idx = np.where(np.abs(resid)>3)[0]
print("outlier iterations (j):", j[out_idx].astype(int).tolist())
np.save(D+"k1_fit.npy", np.array([slope,intercept]))
