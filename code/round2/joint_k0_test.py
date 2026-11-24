# Joint, calibrated test for k0 (pair-sum) on the 8 "k0-weak" base pairs
# (b = 6,10,12,22,24,32,43,61). Two refinements over the prior single-channel
# attempts (improve_k0.py: m2-flag only, k0_hw.py: m2-value HW only, both 0/8):
#
#   1. JOINT channel: combine m2-flag (widened window around k1_loc(j)+1) and
#      m2-value Hamming-weight (widened window around k1_loc(j)) into ONE
#      sum-of-squared-correlations score, folded over j in (b, b+64). A signal
#      too weak to clear the floor on either channel alone might still clear it
#      when their evidence is pooled.
#   2. CALIBRATED null, not a bare "biggest margin" read: for every one of the
#      64 base pairs, also score the identical pipeline against trace samples
#      shifted far away from the real schedule (no causal link to m2) to get an
#      empirical null distribution of the argmax-of-3329 statistic. The 8 weak
#      pairs' real scores are judged against this null's percentiles, not
#      against each other -- so we don't just chase whichever of the 8 looks
#      best (a ghost peak) and declare victory.
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")  # batched GEMMs are now big enough to
                                      # benefit from some threading, but
                                      # unbounded (~26-way) oversubscription
                                      # thrashed more than it helped
import numpy as np, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _paths import D

q = 3329
Rbits = 12
Rmod = 1 << Rbits
qinv = pow(-pow(q, -1, Rmod), 1, Rmod)

U = np.load(D + "U.npy").astype(np.int64)
T = np.load(D + "T.npy")
n = T.shape[0]
half = n // 2
sk, ik = np.load(D + "k1_fit.npy")


def k1_loc(j):
    return sk * j + ik


def redc_flag(t):
    m = (t * qinv) % Rmod
    u = (t + m * q) >> Rbits
    return (u >= q)


def redc_val(t):
    m = (t * qinv) % Rmod
    u = (t + m * q) >> Rbits
    return np.where(u >= q, u - q, u)


HWT = np.array([bin(x).count("1") for x in range(q)], dtype=np.float64)


def nc(x):
    x = x - x.mean(0)
    nn = np.linalg.norm(x, axis=0)
    nn[nn == 0] = 1
    return x / nn


Tn_full = nc(T.astype(np.float64))
Tn_A = nc(T[:half].astype(np.float64))
Tn_B = nc(T[half:].astype(np.float64))
rowsl = {'F': slice(0, n), 'A': slice(0, half), 'B': slice(half, n)}
Tns = {'F': Tn_full, 'A': Tn_A, 'B': Tn_B}

g = np.arange(q, dtype=np.int64)
CH = 512
FLAG_WIN = list(range(-3, 6))     # around k1_loc(j)+1, as improve_k0.py
HW_WIN = list(range(-4, 8))       # around k1_loc(j),   as k0_hw.py


def clamp(s):
    return 0 <= s < 1500


def joint_score(b, shift=0):
    """Sum-of-squared-correlations joint score over flag+HW channels, folded
    over j in (b, b+64). shift!=0 evaluates against trace samples shifted by
    that many columns (used to build the null -- no causal link to m2).
    Grouped by (j, model) so each group is ONE batched GEMM against all of
    its sample columns at once, instead of one tiny GEMV per sample."""
    groups = {}  # (j, model) -> sorted list of samples
    for j in (b, b + 64):
        for d in FLAG_WIN:
            s = int(round(k1_loc(j) + 1 + d)) + shift
            if clamp(s):
                groups.setdefault((j, 'flag'), []).append(s)
        for d in HW_WIN:
            s = int(round(k1_loc(j) + d)) + shift
            if clamp(s):
                groups.setdefault((j, 'hw'), []).append(s)
    score = {k: np.zeros(q) for k in rowsl}
    for lo in range(0, q, CH):
        c = g[lo:lo + CH]
        acc = {k: np.zeros(len(c)) for k in rowsl}
        cache = {}
        for j in (b, b + 64):
            k1v = (U[:, 2 * j] + U[:, 2 * j + 1]) % q
            prod = c[None, :] * k1v[:, None]
            cache[(j, 'flag')] = redc_flag(prod).astype(np.float64)
            cache[(j, 'hw')] = HWT[redc_val(prod)]
        for (j, model), samples in groups.items():
            Mn_all = cache[(j, model)]  # (n, CH)
            for k in rowsl:
                Mn = nc(Mn_all[rowsl[k]])            # (n_k, CH)
                Tc = Tns[k][:, samples]               # (n_k, S)
                acc[k] += ((Mn.T @ Tc) ** 2).sum(axis=1)
        for k in rowsl:
            score[k][lo:lo + len(c)] = acc[k]
    return score


def summarize(score, truth=None):
    sF = score['F']
    o = np.argsort(sF)[::-1]
    top = int(o[0])
    margin = float(sF[o[0]] - sF[o[1]])
    sh = (int(score['A'].argmax()) == top == int(score['B'].argmax()))
    rank_of_truth = None
    if truth is not None:
        rank_of_truth = int((sF >= sF[truth]).sum())  # 1 = best
    return dict(top=top, margin=round(margin, 6), split_half=bool(sh),
                top_score=float(sF[top]), rank_of_truth=rank_of_truth)


t0 = time.time()
fold = json.load(open(D + "folded_recover.json"))
weak = [6, 10, 12, 22, 24, 32, 43, 61]
k0_truth = {r['b']: r['k0'] for r in fold}

print("=== building null distribution: all 64 base pairs, far-shifted windows ===", flush=True)
null_maxes = []
for b in range(64):
    for shift in (300, -300, 450):
        sc = joint_score(b, shift=shift)
        null_maxes.append(float(sc['F'].max()))
    if b % 16 == 0:
        print(" null b=%d t=%.1f" % (b, time.time() - t0), flush=True)
null_maxes = np.array(null_maxes)
p95 = np.percentile(null_maxes, 95)
p99 = np.percentile(null_maxes, 99)
pmax = null_maxes.max()
print("null stats: n=%d mean=%.5f p95=%.5f p99=%.5f max=%.5f" %
      (len(null_maxes), null_maxes.mean(), p95, p99, pmax), flush=True)

print("\n=== positive control: 6 known-good pairs, real windows ===", flush=True)
good_sample = [r['b'] for r in fold if r['k0_sh']][:6]
pc_out = []
for b in good_sample:
    sc = joint_score(b, shift=0)
    s = summarize(sc, truth=k0_truth[b])
    s['b'] = b
    s['truth'] = k0_truth[b]
    s['matches_truth'] = (s['top'] == s['truth'])
    pc_out.append(s)
    print(s, "t=%.1f" % (time.time() - t0), flush=True)

print("\n=== the 8 weak pairs, real windows, judged against the null ===", flush=True)
weak_out = []
for b in weak:
    sc = joint_score(b, shift=0)
    s = summarize(sc)
    s['b'] = b
    s['above_p95'] = bool(s['top_score'] > p95)
    s['above_p99'] = bool(s['top_score'] > p99)
    s['above_null_max'] = bool(s['top_score'] > pmax)
    weak_out.append(s)
    print(s, "t=%.1f" % (time.time() - t0), flush=True)

json.dump(dict(null_maxes=null_maxes.tolist(), p95=p95, p99=p99, null_max=pmax,
                positive_control=pc_out, weak=weak_out),
          open(D + "joint_k0_test.json", "w"))

n_pass99 = sum(x['above_p99'] for x in weak_out)
n_sh = sum(x['split_half'] for x in weak_out)
print("\nSUMMARY: %d/%d weak pairs clear the null's 99th percentile; %d/%d are split-half stable"
      % (n_pass99, len(weak_out), n_sh, len(weak_out)))
print("positive-control sanity: %d/%d known-good pairs reproduced truth"
      % (sum(x['matches_truth'] for x in pc_out), len(pc_out)))
print("DONE", round(time.time() - t0, 1))
