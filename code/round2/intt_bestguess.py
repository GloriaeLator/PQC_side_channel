import json, sys, collections
sys.path.insert(0, "/tmp/claude-1000/-home-nemini-Projects-SYS-PQC-side-channel/77d3779e-6872-46b9-a4f2-d30fb7c3a853/scratchpad/work")
from kyber_ntt import build_vandermonde, gauss_solve_mod, q

d = json.load(open("code/data/final_key_v3.json"))
s = d["s"]
h = s[:128]
h_even = [h[2*m] for m in range(64)]
h_odd  = [h[2*m+1] for m in range(64)]
fhat_even = [h_even[i % 64] for i in range(128)]
fhat_odd  = [h_odd[i % 64] for i in range(128)]

V = build_vandermonde()
f_even = gauss_solve_mod(V, fhat_even, q)
f_odd  = gauss_solve_mod(V, fhat_odd, q)
f = [0]*256
for k in range(128):
    f[2*k]=f_even[k]; f[2*k+1]=f_odd[k]
def centered(v): return v if v<=q//2 else v-q
fc=[centered(v) for v in f]
print("using BEST-GUESS-filled s (tier3 included, not zeroed):")
print("near-zero count |v|<=5:", sum(1 for v in fc if abs(v)<=5))
print("mean abs:", sum(abs(v) for v in fc)/256, " min/max:", min(fc), max(fc))
buckets = collections.Counter()
for v in fc: buckets[abs(v)//200]+=1
print("histogram:", dict(sorted(buckets.items())))
