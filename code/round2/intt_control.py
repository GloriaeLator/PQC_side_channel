import json, random, sys, collections
sys.path.insert(0, "/tmp/claude-1000/-home-nemini-Projects-SYS-PQC-side-channel/77d3779e-6872-46b9-a4f2-d30fb7c3a853/scratchpad/work")
from kyber_ntt import ntt_pair_transform, build_vandermonde, gauss_solve_mod, q

# same missing pattern as real data
unknown_h = {8,9,12,13,20,21,24,25,44,45,48,49,64,65,66,67,76,77,86,87,98,99,116,117,122,123}
unknown_even_m = sorted(m for m in range(64) if 2*m in unknown_h)
unknown_odd_m  = sorted(m for m in range(64) if 2*m+1 in unknown_h)
print("missing even-slots:", len(unknown_even_m), "missing odd-slots:", len(unknown_odd_m))

random.seed(42)
V = build_vandermonde()

def centered(v): return v if v <= q//2 else v - q

for trial in range(3):
    # TRUE small-norm secret: 256 coeffs each in {-2,-1,0,1,2} (CBD-eta2-like)
    f_true = [random.choice([-2,-1,0,1,2]) % q for _ in range(256)]
    f_even_true = [f_true[2*k] for k in range(128)]
    f_odd_true  = [f_true[2*k+1] for k in range(128)]
    # forward transform each half's 128 coeffs -> but our half-transform expects 128-length "f_half"
    # NOTE: f_even_true has 128 entries (k=0..127) representing coeffs f_0,f_2,...,f_254
    fhat_even_true = ntt_pair_transform(f_even_true)
    fhat_odd_true  = ntt_pair_transform(f_odd_true)
    # h_even[m] = fhat_even_true[m] should equal fhat_even_true[m+64] ONLY if period-128 holds;
    # for a generic small-norm secret it will NOT have period-128, so fhat_even has 128 distinct vals,
    # not 64. We must only hide 13 arbitrary known ones (not forced into the period-128 "slot" model).
    # So: hide 13 random positions directly from the 128-length fhat_even/fhat_odd (to mimic 13 missing
    # among 128 each, i.e. ~10% missing, roughly comparable sparsity test)
    idx_even_hide = random.sample(range(128), 26)   # scale similarly: 26/128 missing (~20%)
    idx_odd_hide  = random.sample(range(128), 26)
    fhat_even_obs = [0 if i in idx_even_hide else fhat_even_true[i] for i in range(128)]
    fhat_odd_obs  = [0 if i in idx_odd_hide else fhat_odd_true[i] for i in range(128)]

    f_even_rec = gauss_solve_mod(V, fhat_even_obs, q)
    f_odd_rec  = gauss_solve_mod(V, fhat_odd_obs, q)
    frec = [0]*256
    for k in range(128):
        frec[2*k]=f_even_rec[k]; frec[2*k+1]=f_odd_rec[k]
    fc = [centered(v) for v in frec]
    near0 = sum(1 for v in fc if abs(v)<=5)
    print(f"trial {trial}: missing 26/128 each half -> near-zero count(|v|<=5): {near0}/256, mean_abs={sum(abs(v) for v in fc)/256:.1f}, min/max={min(fc)}/{max(fc)}")
