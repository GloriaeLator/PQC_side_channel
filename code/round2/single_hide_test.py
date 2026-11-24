import json, sys
sys.path.insert(0, "/tmp/claude-1000/-home-nemini-Projects-SYS-PQC-side-channel/77d3779e-6872-46b9-a4f2-d30fb7c3a853/scratchpad/work")
from kyber_ntt import build_vandermonde, gauss_solve_mod, q

d = json.load(open("code/data/final_key_v3.json"))
s = d["s"]; tier = d["tier_per_base"]
h = s[:128]
unknown_h = set()
for b in range(64):
    if tier[b] == 3:
        unknown_h.add(2*b); unknown_h.add(2*b+1)

known_even_m = [m for m in range(64) if 2*m not in unknown_h]
h_even_known = {m: h[2*m] for m in known_even_m}

V = build_vandermonde()
Vinv_rows = None  # we'll solve per-candidate via precomputed Vinv matrix instead of re-solving each time

# precompute Vinv once (solve V * col = e_i for each identity column) -- faster: invert via adjugate-free method
# Simple approach: solve V * X = I (128 solves) to get Vinv, then everything is just matrix-vector products.
def invert_matrix_mod(Vmat, p, n):
    M = [row[:] + [1 if i==j else 0 for j in range(n)] for i,row in enumerate(Vmat)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r][col] % p != 0:
                piv = r; break
        M[col], M[piv] = M[piv], M[col]
        inv = pow(M[col][col], -1, p)
        M[col] = [(x*inv) % p for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] % p != 0:
                factor = M[r][col]
                M[r] = [(M[r][k]-factor*M[col][k]) % p for k in range(2*n)]
    return [row[n:] for row in M]

print("inverting 128x128 Vandermonde (one-time)...")
Vinv = invert_matrix_mod(V, q, 128)
print("done")

def centered(v): return v if v <= q//2 else v - q

# test: hide ONE known even value at a time (try a handful of different held-out m's)
import random
random.seed(0)
test_ms = random.sample(known_even_m, 5)
for hide_m in test_ms:
    true_val = h_even_known[hide_m]
    other_even = {m: v for m, v in h_even_known.items() if m != hide_m}
    # fill: known (minus hidden) correctly, truly-unknown (13) as 0, hidden slot as candidate x
    def build_fhat(x_val):
        h_even = [0]*64
        for m in range(64):
            if m == hide_m:
                h_even[m] = x_val
            elif m in other_even:
                h_even[m] = other_even[m]
            else:
                h_even[m] = 0  # genuinely unknown (13 of them)
        return [h_even[i % 64] for i in range(128)]

    best = None
    scores = []
    for x in range(q):
        fhat = build_fhat(x)
        f_even = [sum(Vinv[k][i]*fhat[i] for i in range(128)) % q for k in range(128)]
        fc = [centered(v) for v in f_even]
        score = sum(v*v for v in fc)  # sum of squares; smaller = "smaller norm"
        scores.append((score, x))
    scores.sort()
    top5 = scores[:5]
    true_rank = next(i for i,(sc,x) in enumerate(scores) if x==true_val)
    print(f"hide_m={hide_m} true_val={true_val} true_rank(by smallness)={true_rank}/{q} top5={top5}")
