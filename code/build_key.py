"""Assemble the final 256-coefficient key and confidence tiers.

Inputs (in $KYBER_DATA):
  folded_recover.json    per base-pair b in 0..63: k0, s_even, s_odd, k0_sh, split_sh, high
  combined_score.json    per single iteration j (k0-confident ones): s_even, s_odd, high

Tiers (per base pair b, each covering 4 coefficients: 2b,2b+1 and their period twins +128):
  Tier 1: folded `high` AND the two independent single-pair recoveries j=b and j=b+64
          both `high` and in agreement  -> strongest
  Tier 2: folded `high` only
  Tier 3: neither (unresolved)

The secret has period 128 (s[i] == s[i+128]), verified separately, so each base
pair b fills coefficients 2b, 2b+1, 2b+128, 2b+129.

Outputs: final_key_v3.json, key_guess_v3.csv
"""
import json
from _paths import D

fold = json.load(open(D + "folded_recover.json"))
cs = json.load(open(D + "combined_score.json"))

# single-pair high-confidence recoveries, keyed by iteration j
cs_high = {e["j"]: (e["s_even"], e["s_odd"]) for e in cs if e["high"]}

s = [0] * 256
tier_per_base = [3] * 64
for r in fold:
    b = r["b"]
    se, so = r["s_even"], r["s_odd"]
    for off in (0, 128):
        s[2 * b + off] = se
        s[2 * b + 1 + off] = so
    if r["high"]:
        indep = (b in cs_high and (b + 64) in cs_high
                 and cs_high[b] == cs_high[b + 64] == (se, so))
        tier_per_base[b] = 1 if indep else 2

tier1 = [b for b in range(64) if tier_per_base[b] == 1]
tier2 = [b for b in range(64) if tier_per_base[b] == 2]
tier3 = [b for b in range(64) if tier_per_base[b] == 3]
hint_ok = (s[0] == 838 and s[1] == 2478 and s[128] == 838 and s[129] == 2478)
period_128 = all(s[i] == s[i + 128] for i in range(128))

out = {"s": s, "tier_per_base": tier_per_base, "hint_ok": hint_ok,
       "tier1_base": tier1, "tier2_base": tier2, "tier3_base": tier3,
       "period_128": period_128}
json.dump(out, open(D + "final_key_v3.json", "w"))
with open(D + "key_guess_v3.csv", "w") as f:
    f.write(",".join(map(str, s)))

print("hint_ok:", hint_ok, " period_128:", period_128)
print("Tier 1:", len(tier1), "base pairs (", 4 * len(tier1), "coeffs )")
print("Tier 2:", len(tier2), "base pairs (", 4 * len(tier2), "coeffs )")
print("Tier 3:", len(tier3), "base pairs (", 4 * len(tier3), "coeffs ) -- unresolved")
print("recovered (Tier 1+2):", 4 * (len(tier1) + len(tier2)), "/ 256 coefficients")
