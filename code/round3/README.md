# Round 3: a matched-filter detector on the correction-flag channels

Scope: treat the 212/256 result in `../../results/final_key_v4.json` as settled;
improve the *detector* rather than add a new leakage channel, and re-test the 11
pairs left at the noise floor (`b = 4,6,12,22,24,33,38,49,58,61`).

## The one change

Rounds 1-2 read each flag channel at its single best trace column and summed
squared correlations. The correction-flag event is not one sample wide: at
~4 samples/iteration it spreads over the short window around the fitted timing.
Reading one column throws away that spread.

Round 3 replaces the single-sample correlation with the **matched filter**, the
SNR-optimal linear detector for a known-shape signal in additive noise:

1. Learn the flag's leakage shape `tau` over a `+/-3`-sample window from the
   212 already-recovered coefficients (mean flag-on window minus flag-off).
2. Project each trace window onto `tau` -> one scalar per trace.
3. Correlate the public-input-predicted flag against that projection.

Everything else is unchanged from round 2: the public-input flag model (no
ghost), the period-128 fold `j <-> j+64`, independent-leg agreement as the gold
standard, and a shifted-window calibrated null.

## Result: +1 fully-recovered pair, +1 pair-sum

`matched_filter.py` (positive control reproduces all known pairs; null leg
agreement 0/20):

- **`b=43` recovered -> Tier 1.** The matched-filter `k0` detector's two
  independent legs agree (`j=43`, `j=107` -> `k0=3293`), the same `k0` round 1
  had but could not confirm, and the `m1` split legs independently agree
  (`s_odd=984`, so `s_even=2309`). Both channels cross-validate. The round-1
  fold already had this split split-half consistent. `promote_v5.py` lifts it
  to Tier 1 -> **final_key_v5.json, 216/256.**
- **`b=12` pair-sum confirmed.** `k0=3324` (legs agree, matches round 1,
  null-calibrated), but the split does not cross-validate, so it stays Tier 3
  with `s_even + s_odd == 3324` recorded as a constraint, not a full recovery.
- The other stuck pairs show **no** leg agreement even under the optimal
  detector, including the full `m0+m1+k2` matched-filter split (all split-half
  inconsistent). This is the strongest statement yet that the remaining pairs
  are a **data/SNR limit, not a modelling one**: when the SNR-optimal detector
  plus the period twin still finds nothing, the signal is not in these traces.

## The remaining 40 coefficients

For these pairs the true correlation sits near 0.015 against a ~0.023 noise
floor. Correlation SNR grows as sqrt(N), so clearing them needs roughly
`(0.023/0.015)^2 ~ 2.3x` more traces (~70k vs the 30,001 we have). From this
capture, 216/256 is the ceiling; more trace data is the only remaining lever.

## Run

```bash
export KYBER_DATA=$PWD/code/data
python code/round3/matched_filter.py   # -> matched_filter.json (control, null, recoveries)
python code/round3/promote_v5.py       # -> final_key_v5.json, key_guess_v5.csv (216/256)
```
