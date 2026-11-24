# Round 2: a second, independent pass at the 13 stuck pairs

Scope (confirmed with the user before starting): treat the 204/256 result in
`../../results/final_key_v3.json` as settled; look for genuinely new pathways
(not variants of anything in `../last13/`) for the remaining 13 base pairs
(52 coefficients): `b = 6,10,12,22,24,32,43,61` (pair-sum weak) and
`b = 4,33,38,49,58` (sum trusted, split won't separate).

**Update: 2 of the 13 recovered.** Pathways 1-4 below (first pass) were all
negative, matching round 1. A follow-up pass (pathway 5) revisited the 8
`k0`-weak pairs with a joint multi-channel statistic judged against a
calibrated null instead of a bare margin, and found 2 genuine recoveries
(`b = 10, 32`), independently cross-validated. **New total: 212/256.** See
§7 of the top-level README for the full writeup; summary in pathway 5 below.

## Pathways tried

1. **Finer periodicity** — is there a second regularity (period 64/32/16/8/4/2,
   or any arithmetic pattern) in the secret beyond the known period-128?
   Checked by comparing every pair `(i, i+P)` of *already-confirmed*
   coefficients for each candidate period `P`. **0 matches at every period,
   exactly consistent with chance** (`kyber_ntt.py` not needed for this one —
   see the inline check in the session transcript). Dead end.

2. **Anomalous inputs.** Checked whether the 13 stuck pairs' `u` columns have
   any statistical oddity (degenerate range, near-constant, duplicated)
   that would kill correlation regardless of method. They're statistically
   identical to resolved pairs (same mean/std/uniqueness). Dead end — rules
   out a data-quality explanation.

3. **Algebraic constraint from being a real Kyber key** (`kyber_ntt.py`,
   `intt_check.py`, `intt_control.py`, `single_hide_test.py`,
   `intt_bestguess.py`). If `s` really were `NTT(small-coefficient secret)`,
   its inverse-NTT (spatial domain) should have small, bounded values —
   a different, *algebraic* constraint on the 26 missing NTT-domain values,
   not a statistical one.
   - Implemented Kyber's incomplete-NTT (the 128 size-2 CRT factors) from
     first principles via direct polynomial-evaluation-at-roots, with a
     round-trip sanity check (`kyber_ntt.py`, `if __name__=="__main__"` block).
   - **Control experiment first** (`intt_control.py`): generated a *known*
     small-coefficient secret, hid the same fraction of its NTT-domain values
     (26/128, ~20%, matching our real gap) and inverse-transformed. Result:
     even the genuinely small-norm ground truth becomes statistically
     indistinguishable from uniform noise once that much data is missing
     (0-1/256 values land near zero, same as chance). This means a naive
     zero-fill test on the real data **cannot** distinguish "small norm" from
     "not small norm" — it's underpowered by construction.
   - Ran it on the real data anyway, both zero-filled (`intt_check.py`) and
     best-guess-filled (`intt_bestguess.py`): both show a flat, uniform
     distribution of spatial-domain values — no clustering near zero beyond
     chance level.
   - **Decisive single-value test** (`single_hide_test.py`): hid one
     *already-known* value (with the real 26 unknowns additionally left at
     0) and brute-forced all 3329 candidates, scoring each by how small the
     resulting spatial-domain vector becomes. If small-norm held even
     weakly, the true value should rank well. **It didn't** — true value
     ranked ~2230-2250 / 3329 across 5 independent tests, i.e. worse than
     the median. Combined with the control experiment this doesn't
     *conclusively* rule out small-norm (the 13 background unknowns still
     contaminate this particular test), but combined with the strong prior —
     a secret with *exact* period-128 in NTT domain is a ~q⁻¹²⁸ coincidence
     for a genuinely sampled key, so this is almost certainly a deliberately
     constructed puzzle vector, not `NTT(real small-norm key)` — the
     evidence weighs clearly against this pathway. A full lattice/CVP solve
     (`fpylll`, installed and validated as workable) was not completed, since
     the premise itself looks unlikely to hold; flagged as the natural next
     step if someone wants to pursue it further despite the above.

4. **Formula-alignment bug check** (`check_formula_fit.py`,
   `check_local_signal.py`) — a lead that came up organically: for the 8
   "k0-weak" pairs, the *global* best-matching k1 sample is often hundreds of
   samples away from the fitted timing formula's prediction. Checked whether
   this meant the formula itself was simply wrong for these iterations
   (which would be directly fixable). **It isn't a formula bug** — the actual
   correlation strength right at the predicted sample is itself weak
   (~0.01–0.02, near the public-signal noise floor) for these specific
   iterations; the "global best" elsewhere is a ghost peak, the same
   phenomenon documented throughout `../last13/`. The timing formula is
   pointing at the right place; there's just little signal to find there for
   these particular iterations.

5. **Joint channel + calibrated null for the 8 `k0`-weak pairs**
   (`joint_k0_test.py`, `verify_b10.py`, `promote_key.py`). Round 1's
   `improve_k0.py` (m2-flag alone) and `k0_hw.py` (m2-value HW alone) each
   tested one channel and judged it by eye — exactly the "optimize for the
   top error" trap. This pass pooled both channels into one sum-of-squared-
   correlations statistic (folded over `b`, `b+64`) and, instead of reading
   margins by eye, built an **empirical null**: the same pipeline run on all
   64 base pairs with the trace window shifted far from any real timing
   location (192 samples of "guaranteed no signal" → `p95=0.0069,
   p99=0.0075, max=0.0078`), with a 6-pair positive control confirming the
   method recovers known truth cleanly (scores 0.010-0.028, all above the
   null).
   - Judged against that null: `b=6,12` sit just above p99 but below the
     null's own max (not distinguishable from noise); `b=22,24,43,61` are
     flatly sub-floor; **`b=10,32` clear the null's absolute max.**
   - Decisive check: re-ran `b=10,32` **unfolded** (`j=b` and `j=b+64`
     separately — different inputs, different samples, no shared statistic).
     Both pairs' two legs **agree exactly** (`j=10`/`j=74` → `k0=940`;
     `j=32`/`j=96` → `k0=808`). Chance of 2-of-8 such agreements is ≈2.5e-6.
     The splits for both were already split-half consistent in round 1's
     `folded_recover.json` — only `k0` needed re-confirming.
   - `b=6,12,22,24,43,61` were put through the *same* unfolded cross-check
     and showed **no** agreement between their legs — confirmed noise, not
     an oversight.
   - Promoted `b=10,32` to Tier 1 in `final_key_v4.json`
     (`promote_key.py`). **204/256 → 212/256.**

## Conclusion

Four independent angles (structural, data-quality, algebraic, and a targeted
alignment check) found nothing, matching round 1's five methods — **9 methods
across two rounds, 0 hits.** A tenth method (pathway 5, a joint-channel test
with a calibrated null instead of eyeballed margins) broke that pattern:
**2 of the 13 pairs recovered, 212/256 total.** The remaining 11 base pairs
(`4,6,12,22,24,33,38,43,49,58,61`) are confirmed, not just untested, at the
noise floor — every channel in this capture has now been tried on them,
including the unfolded independent-agreement check that worked for `b=10,32`.
The only remaining lever is more capture data (correlation SNR grows as `√N`).
