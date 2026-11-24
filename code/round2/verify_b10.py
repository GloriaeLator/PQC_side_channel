# Cross-validate the one joint_k0_test candidate that cleared the null's
# absolute max (b=10, k0=940): does it hold up to the SAME independent-fold
# check that validated the original 204/256 (j and j+64 recovering the same
# value from separate inputs and separate trace samples), rather than trusting
# the single folded statistic? Also split-half (A/B) each unfolded leg alone.
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np, json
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
FLAG_WIN = list(range(-3, 6))
HW_WIN = list(range(-4, 8))


def clamp(s):
    return 0 <= s < 1500


def single_j_score(j):
    """Same joint flag+HW statistic as joint_k0_test.py, but for ONE j only
    (no fold) -- so j=10 and j=74 are fully independent evaluations."""
    groups = {}
    for d in FLAG_WIN:
        s = int(round(k1_loc(j) + 1 + d))
        if clamp(s):
            groups.setdefault('flag', []).append(s)
    for d in HW_WIN:
        s = int(round(k1_loc(j) + d))
        if clamp(s):
            groups.setdefault('hw', []).append(s)
    score = {k: np.zeros(q) for k in rowsl}
    for lo in range(0, q, CH):
        c = g[lo:lo + CH]
        acc = {k: np.zeros(len(c)) for k in rowsl}
        k1v = (U[:, 2 * j] + U[:, 2 * j + 1]) % q
        prod = c[None, :] * k1v[:, None]
        cache = {'flag': redc_flag(prod).astype(np.float64),
                 'hw': HWT[redc_val(prod)]}
        for model, samples in groups.items():
            Mn_all = cache[model]
            for k in rowsl:
                Mn = nc(Mn_all[rowsl[k]])
                Tc = Tns[k][:, samples]
                acc[k] += ((Mn.T @ Tc) ** 2).sum(axis=1)
        for k in rowsl:
            score[k][lo:lo + len(c)] = acc[k]
    return score


def summarize(score):
    sF = score['F']
    o = np.argsort(sF)[::-1]
    top = int(o[0])
    margin = float(sF[o[0]] - sF[o[1]])
    sh = (int(score['A'].argmax()) == top == int(score['B'].argmax()))
    return dict(top=top, margin=round(margin, 6), top_score=float(sF[top]),
                split_half=bool(sh))


print("=== unfolded cross-check: b=10 means j=10 and j=74 independently ===")
r10 = summarize(single_j_score(10))
r74 = summarize(single_j_score(74))
print("j=10:", r10)
print("j=74:", r74)
agree = (r10['top'] == r74['top'])
print("\nj=10 and j=74 agree on k0:", agree,
      "(both give %d, %d)" % (r10['top'], r74['top']))
print("folded claim was k0=940 for b=10 -- matches j=10 alone:", r10['top'] == 940,
      "matches j=74 alone:", r74['top'] == 940)

json.dump(dict(j10=r10, j74=r74, agree=bool(agree)),
          open(D + "verify_b10.json", "w"))
