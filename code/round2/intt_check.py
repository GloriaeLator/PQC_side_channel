import json, sys
sys.path.insert(0, "/tmp/claude-1000/-home-nemini-Projects-SYS-PQC-side-channel/77d3779e-6872-46b9-a4f2-d30fb7c3a853/scratchpad/work")
from kyber_ntt import ntt_pair_transform, build_vandermonde, gauss_solve_mod, q

d = json.load(open("code/data/final_key_v3.json"))
s = d["s"]; tier = d["tier_per_base"]
h = s[:128]
unknown_h = set()
for b in range(64):
    if tier[b] == 3:
        unknown_h.add(2*b); unknown_h.add(2*b+1)
print("unknown h positions:", sorted(unknown_h))

h_even = [h[2*m] if 2*m not in unknown_h else 0 for m in range(64)]
h_odd  = [h[2*m+1] if (2*m+1) not in unknown_h else 0 for m in range(64)]

# fhat_even[i] = h_even[i mod 64]; build full 128-length fhat arrays
fhat_even = [h_even[i % 64] for i in range(128)]
fhat_odd  = [h_odd[i % 64] for i in range(128)]

V = build_vandermonde()
f_even = gauss_solve_mod(V, fhat_even, q)
f_odd  = gauss_solve_mod(V, fhat_odd, q)

f = [0]*256
for k in range(128):
    f[2*k] = f_even[k]
    f[2*k+1] = f_odd[k]

def centered(v): return v if v <= q//2 else v - q
fc = [centered(v) for v in f]
print("spatial f (centered), first 40:", fc[:40])
import collections
print("value counts near zero:", sum(1 for v in fc if abs(v)<=5))
print("min/max:", min(fc), max(fc))
print("mean abs:", sum(abs(v) for v in fc)/256)
# histogram buckets
buckets = collections.Counter()
for v in fc:
    buckets[abs(v)//200] += 1
print("abs-value decile-ish histogram (bucket=200):", dict(sorted(buckets.items())))
