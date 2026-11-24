# Promote b=10 and b=32 from Tier 3 (unresolved) to confident, based on
# round-2 evidence (joint_k0_test.py + verify_b10.py): independent unfolded
# j and j+64 recoveries of k0 agree exactly, AND the pre-existing split
# (from folded_recover.json, computed before this round and blind to it)
# is split-half consistent. Same two-independent-legs standard as the
# original Tier 1 criterion in build_key.py, just reached via the k0 channel
# instead of the split channel. See code/round2/README.md for the evidence.
import json
from _paths import D

d = json.load(open(D + "final_key_v3.json"))
s = d["s"]
tier_per_base = d["tier_per_base"]
fold = {r["b"]: r for r in json.load(open(D + "folded_recover.json"))}

PROMOTED = [10, 32]
evidence = {}
for b in PROMOTED:
    assert tier_per_base[b] == 3, "expected %d to be Tier 3 before promotion" % b
    r = fold[b]
    assert r["split_sh"], "split must already be split-half consistent"
    se, so = r["s_even"], r["s_odd"]
    assert (se + so) % 3329 == r["k0"], "split must sum to the recovered k0"
    for off in (0, 128):
        assert s[2 * b + off] == se and s[2 * b + 1 + off] == so
    tier_per_base[b] = 1
    evidence[b] = dict(k0=r["k0"], s_even=se, s_odd=so,
                        note="unfolded j=%d and j=%d independently agree on k0=%d "
                             "(code/round2/verify_b10.py); split was already "
                             "split-half consistent" % (b, b + 64, r["k0"]))

tier1 = [b for b in range(64) if tier_per_base[b] == 1]
tier2 = [b for b in range(64) if tier_per_base[b] == 2]
tier3 = [b for b in range(64) if tier_per_base[b] == 3]
hint_ok = (s[0] == 838 and s[1] == 2478 and s[128] == 838 and s[129] == 2478)
period_128 = all(s[i] == s[i + 128] for i in range(128))

out = {"s": s, "tier_per_base": tier_per_base, "hint_ok": hint_ok,
       "tier1_base": tier1, "tier2_base": tier2, "tier3_base": tier3,
       "period_128": period_128, "round2_promoted_base": PROMOTED,
       "round2_promotion_evidence": evidence}
json.dump(out, open(D + "final_key_v4.json", "w"))
with open(D + "key_guess_v4.csv", "w") as f:
    f.write(",".join(map(str, s)))

print("hint_ok:", hint_ok, " period_128:", period_128)
print("Tier 1:", len(tier1), "base pairs (", 4 * len(tier1), "coeffs )")
print("Tier 2:", len(tier2), "base pairs (", 4 * len(tier2), "coeffs )")
print("Tier 3:", len(tier3), "base pairs (", 4 * len(tier3), "coeffs ) -- still unresolved:", tier3)
print("recovered (Tier 1+2):", 4 * (len(tier1) + len(tier2)), "/ 256 coefficients")
