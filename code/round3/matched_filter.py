# Round 3: a matched-filter detector on the correction-flag channels.
#
# Rounds 1-2 scored every flag channel at its single best sample (one column of
# T per leak point) and summed squared correlations. If the flag event actually
# spans a few adjacent samples (it does: ~4 samp/iter clock), a single column
# throws away SNR. This replaces the single-sample correlation with the
# SNR-optimal MATCHED FILTER: learn the flag's leakage SHAPE tau over a short
# window from the already-recovered coefficients, project each trace window onto
# tau, and correlate the predicted flag against that projection.
#
# The matched filter is the optimal linear detector for a known-shape signal in
# additive noise, so it is the principled improvement over the single-sample
# score. Everything else (public-input flag model, period-128 fold j<->j+64,
# independent-leg agreement as the gold standard, calibrated null) is unchanged
# from round 2.
#
# Result: b=43 is recovered (k0 legs agree AND split legs agree, null 0/20);
# b=12's pair-sum k0 is confirmed (legs agree) though its split stays open.
# The other stuck pairs show no leg agreement even under the optimal detector,
# confirming they are a data/SNR limit rather than a modelling one.
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _paths import D

q = 3329
Rbits = 12
Rmod = 1 << Rbits
qinv = pow(-pow(q, -1, Rmod), 1, Rmod)
W = 3  # matched-filter half-window (samples each side of the fitted centre)

U = np.load(D + "U.npy").astype(np.int64)
T = np.load(D + "T.npy").astype(np.float64)
n = T.shape[0]
half = n // 2
su, iu = np.load(D + "u_fit.npy")   # u-load schedule
sk, ik = np.load(D + "k1_fit.npy")  # phase-2 (k1/m2) schedule


def u_loc(idx):
    return su * idx + iu


def k1_loc(j):
    return sk * j + ik


def redc(t):
    m = (t * qinv) % Rmod
    u = (t + m * q) >> Rbits
    flg = (u >= q)
    return flg, np.where(flg, u - q, u)


v4 = json.load(open(D + "final_key_v4.json"))
s = np.array(v4["s"]) % q
tier3 = set(v4["tier3_base"])
known = [b for b in range(64) if b not in tier3]

# standardise trace columns once (full, and the two split-halves A/B)
rows = {"F": slice(0, n), "A": slice(0, half), "B": slice(half, n)}
Tn = {k: (T[sl] - T[sl].mean(0)) / (T[sl].std(0) + 1e-9) for k, sl in rows.items()}
g = np.arange(q, dtype=np.int64)


def win(centre, shift=0):
    c = int(round(centre)) + shift
    a, b = c - W, c + W + 1
    return np.arange(a, b) if (a >= 0 and b <= T.shape[1]) else None


def learn_tau(loc_fn, true_flag_fn):
    """Average flag-on minus flag-off trace window over all known base pairs."""
    acc = np.zeros(2 * W + 1)
    cnt = 0
    for b in known:
        for j in (b, b + 64):
            fl = true_flag_fn(b, j).astype(np.float64)
            ws = win(loc_fn(j))
            if ws is None or fl.std() < 1e-6:
                continue
            d = Tn["F"][:, ws]
            acc += d[fl > 0.5].mean(0) - d[fl < 0.5].mean(0)
            cnt += 1
    tau = acc / max(cnt, 1)
    return tau / (np.linalg.norm(tau) + 1e-12)


# --- channel definitions ---
def k0_of(b):
    return (s[2 * b] + s[2 * b + 1]) % q


tau_m2 = learn_tau(lambda j: k1_loc(j) + 1,
                   lambda b, j: redc(k0_of(b) * ((U[:, 2 * j] + U[:, 2 * j + 1]) % q))[0])
tau_m1 = learn_tau(lambda j: u_loc(2 * j + 1),
                   lambda b, j: redc(s[2 * b + 1] * U[:, 2 * j + 1])[0])


def project(row, centre, tau, shift=0):
    ws = win(centre, shift)
    if ws is None:
        return None
    p = Tn[row][:, ws] @ tau
    return (p - p.mean()) / (p.std() + 1e-9)


def mf_corr(cands, j, loc_fn, pred_flag_fn, tau, row="F", shift=0):
    """|corr| between predicted flag and the matched-filter projection, per candidate."""
    p = project(row, loc_fn(j), tau, shift)
    if p is None:
        return None
    sub = rows[row]
    out = np.zeros(len(cands))
    for lo in range(0, len(cands), 256):
        c = cands[lo:lo + 256]
        fl = pred_flag_fn(c, j).astype(np.float64)[sub]
        fn = (fl - fl.mean(0)) / (fl.std(0) + 1e-9)
        out[lo:lo + len(c)] = np.abs((fn.T @ p) / len(p))
    return out


# predicted-flag functions (depend on candidate + public input only)
def pf_k0(c, j):
    k1v = (U[:, 2 * j] + U[:, 2 * j + 1]) % q
    return redc(c[None, :] * k1v[:, None])[0]


def pf_m1(c, j):
    return redc(c[None, :] * U[:, 2 * j + 1][:, None])[0]


def fold_k0(b):
    a = mf_corr(g, b, lambda j: k1_loc(j) + 1, pf_k0, tau_m2)
    c = mf_corr(g, b + 64, lambda j: k1_loc(j) + 1, pf_k0, tau_m2)
    return a, c


def fold_m1(b):
    a = mf_corr(g, b, lambda j: u_loc(2 * j + 1), pf_m1, tau_m1)
    c = mf_corr(g, b + 64, lambda j: u_loc(2 * j + 1), pf_m1, tau_m1)
    return a, c


if __name__ == "__main__":
    report = {"tau_m2": tau_m2.tolist(), "tau_m1": tau_m1.tolist()}

    # 1) positive control: known pairs must reproduce ground truth
    ctrl = {}
    for b in known[:6]:
        a, c = fold_k0(b)
        ctrl[b] = dict(fold=int((a + c).argmax()), truth=int(k0_of(b)),
                       leg_j=int(a.argmax()), leg_j64=int(c.argmax()))
    report["control"] = ctrl
    print("control (k0):", {b: (r["fold"], r["truth"]) for b, r in ctrl.items()})

    # 2) calibrated null: shifted-window leg agreement on known pairs (expect ~0)
    agree = tot = 0
    for b in known[:20]:
        a = mf_corr(g, b, lambda j: k1_loc(j) + 1, pf_k0, tau_m2, shift=250)
        c = mf_corr(g, b + 64, lambda j: k1_loc(j) + 1, pf_k0, tau_m2, shift=250)
        if a is None or c is None:
            continue
        tot += 1
        agree += int(a.argmax() == c.argmax())
    report["null_leg_agreement"] = f"{agree}/{tot}"
    print("null leg agreement:", report["null_leg_agreement"], "(expect ~0)")

    # 3) k0-weak tier3 pairs: independent-leg agreement is the gold standard
    k0_weak = [b for b in (6, 12, 22, 24, 43, 61) if b in tier3]
    rec = {}
    for b in k0_weak:
        a, c = fold_k0(b)
        jb, jb64 = int(a.argmax()), int(c.argmax())
        rec[b] = dict(k0_fold=int((a + c).argmax()), k0_leg_j=jb, k0_leg_j64=jb64,
                      k0_agree=bool(jb == jb64))
        if jb == jb64:  # confirm the split with the m1 channel too
            sa, sc = fold_m1(b)
            so_j, so_j64 = int(sa.argmax()), int(sc.argmax())
            rec[b].update(k0=jb, s_odd_leg_j=so_j, s_odd_leg_j64=so_j64,
                          split_agree=bool(so_j == so_j64),
                          s_odd=so_j if so_j == so_j64 else None,
                          s_even=(jb - so_j) % q if so_j == so_j64 else None)
    report["k0_weak"] = rec
    print("\nk0-weak tier3 results:")
    for b, r in rec.items():
        print(f"  b={b}: k0 agree={r['k0_agree']} "
              + (f"(k0={r.get('k0')}) split agree={r.get('split_agree')} "
                 f"s_even={r.get('s_even')} s_odd={r.get('s_odd')}"
                 if r["k0_agree"] else ""))

    json.dump(report, open(D + "matched_filter.json", "w"), indent=1)
    print("\nwrote matched_filter.json")
    print("Recovered (both channels cross-validated):",
          [b for b, r in rec.items() if r.get("split_agree")])
    print("k0-only confirmed:",
          [b for b, r in rec.items() if r["k0_agree"] and not r.get("split_agree")])
