# Promote b=43 from Tier 3 to Tier 1 on round-3 evidence
# (code/round3/matched_filter.py): the matched-filter k0 detector recovers k0
# with the two independent unfolded legs (j=43, j=107) agreeing exactly, the
# same k0 the round-1 fold had but could not confirm, and calibrated against a
# shifted-window null (0/20 false agreements). The split for b=43 was already
# split-half consistent in folded_recover.json (round 1, blind to this round),
# and the matched-filter m1 split legs independently agree on it too. So both
# channels cross-validate -- the strongest tier, same standard as round 2's
# b=10/32 promotion, reached through the k0 channel with the optimal detector.
#
# b=12: its pair-sum k0=3324 is likewise confirmed (matched-filter legs agree,
# matches round 1), but its split does not cross-validate, so it stays Tier 3
# with the k0 recorded as a constraint (s_even + s_odd == 3324) rather than a
# full recovery.
import json
from _paths import D

d = json.load(open(D + "final_key_v4.json"))
s = d["s"]
tier_per_base = d["tier_per_base"]
fold = {r["b"]: r for r in json.load(open(D + "folded_recover.json"))}
mf = json.load(open(D + "matched_filter.json"))["k0_weak"]

PROMOTED = [43]
evidence = {}
for b in PROMOTED:
    assert tier_per_base[b] == 3, "expected %d to be Tier 3 before promotion" % b
    m = mf[str(b)]
    assert m["k0_agree"] and m["split_agree"], "both channels must cross-validate"
    r = fold[b]
    assert r["split_sh"], "split must already be split-half consistent"
    se, so = r["s_even"], r["s_odd"]
    assert (se + so) % 3329 == m["k0"] == r["k0"], "split must sum to recovered k0"
    assert m["s_even"] == se and m["s_odd"] == so, "mf split must match fold split"
    for off in (0, 128):
        assert s[2 * b + off] == se and s[2 * b + 1 + off] == so
    tier_per_base[b] = 1
    evidence[b] = dict(k0=m["k0"], s_even=se, s_odd=so,
                       note="matched-filter k0 legs j=%d,j=%d agree on %d "
                            "(null 0/20); split legs agree (%d,%d) and round-1 "
                            "split was split-half consistent "
                            "(code/round3/matched_filter.py)"
                            % (b, b + 64, m["k0"], so, so))

# b=12: k0 confirmed, split open -> record constraint, keep Tier 3
k0_only = {}
if "12" in mf and mf["12"]["k0_agree"] and not mf["12"].get("split_agree"):
    k0_only[12] = dict(k0=mf["12"]["k0"],
                       note="pair-sum confirmed (matched-filter legs agree, "
                            "matches round 1, null-calibrated); split unresolved "
                            "-> s_even + s_odd == %d" % mf["12"]["k0"])

tier1 = [b for b in range(64) if tier_per_base[b] == 1]
tier2 = [b for b in range(64) if tier_per_base[b] == 2]
tier3 = [b for b in range(64) if tier_per_base[b] == 3]
hint_ok = (s[0] == 838 and s[1] == 2478 and s[128] == 838 and s[129] == 2478)
period_128 = all(s[i] == s[i + 128] for i in range(128))

out = {"s": s, "tier_per_base": tier_per_base, "hint_ok": hint_ok,
       "tier1_base": tier1, "tier2_base": tier2, "tier3_base": tier3,
       "period_128": period_128,
       "round2_promoted_base": d.get("round2_promoted_base", []),
       "round2_promotion_evidence": d.get("round2_promotion_evidence", {}),
       "round3_promoted_base": PROMOTED,
       "round3_promotion_evidence": evidence,
       "round3_k0_only_base": k0_only}
json.dump(out, open(D + "final_key_v5.json", "w"))
with open(D + "key_guess_v5.csv", "w") as f:
    f.write(",".join(map(str, s)))

print("hint_ok:", hint_ok, " period_128:", period_128)
print("Tier 1:", len(tier1), "base pairs (", 4 * len(tier1), "coeffs )")
print("Tier 2:", len(tier2), "base pairs (", 4 * len(tier2), "coeffs )")
print("Tier 3:", len(tier3), "base pairs (", 4 * len(tier3), "coeffs ) -- unresolved:", tier3)
print("recovered (Tier 1+2):", 4 * (len(tier1) + len(tier2)), "/ 256 coefficients")
print("k0-only confirmed (constraint, not full):", list(k0_only))
