# Kyber (ML-KEM) PWM Side-Channel Challenge — Progress

Recover all 256 coefficients of a withheld secret polynomial `s` from power
traces of a hardware pointwise multiplication `F(s, u)`, given the public inputs
`u`, the observation vectors, and the known algorithm for `F` — **without ever
observing `OUT`**. Hint: `s[0] = 838`, `s[1] = 2478`.

- Data: `cw305_traces_ML_KEM_PWM.csv` (30001 × 1500 power samples) and
  `polynomials_U.csv` (30001 × 256 public inputs), `q = 3329`, `R = 2^12`.
- Source: CW305 FPGA capture, IIT Kanpur Settlor Lab.

## Headline result

**216 / 256 coefficients recovered** at medium/high confidence, with the hint
reproduced end-to-end (and independently re-derived from the period-128 twin).
The answer is in [`results/final_key_v5.json`](results/final_key_v5.json) and
[`results/key_guess_v5.csv`](results/key_guess_v5.csv) (`v3`/`v4` kept for
history — see §7 for round 2 and §8 for round 3). Round 3 (§8) adds one more
base pair (`b=43`, +4 coeffs) with a matched-filter detector, and confirms the
pair-sum of a second (`b=12`).

| Tier | Criterion | Base pairs | Coefficients |
|---|---|---|---|
| **1** | folded split-half **and** independent `j ↔ j+64` agreement | 30 | 120 |
| **2** | folded split-half only | 24 | 96 |
| 3 | unresolved (noise floor) | 10 | 40 |

**Tier 1+2 = 216/256.** Two of the original 13 unresolved base pairs
(`b = 10, 32`) were recovered in a second round (§7) by combining two k0 leak
channels and judging the result against a calibrated null instead of a bare
margin, and a third (`b = 43`) in round 3 (§8) with a matched-filter detector.
The remaining 10 are at the noise floor on every channel across all three
rounds — a *data* limit, not a modeling one.

> Ground-truth note: the only externally verifiable coefficients are the hinted
> `s[0], s[1]` (recovered correctly, and reproduced by the period twin `s[128],
> s[129]`). Every other value rests on **statistical** validators (split-half
> agreement, pure-noise false-positive ≈ 0.03% for a 3329-way pick, plus the
> independent period-128 agreement), not a check against the real `OUT`.

---

## 1. The leakage model: correlate the correction *bit*, not the value

`F` is built from Montgomery multiplications `Montgomery(a,b) = a·b·R⁻¹ mod q`,
each ending in a conditional subtraction (REDC): compute `u = (t + m·q) >> 12`,
then `if u >= q: u -= q`. That conditional subtract is real hardware (a
comparator + mux) and leaks as a **binary, high-swing branch event** — a much
stronger side channel than the continuous arithmetic value.

Modelling that one bit instead of the value was the key unlock:

| Target at iteration 0 | Value model ρ | Flag model ρ | Margin to 2nd-best |
|---|---|---|---|
| `k0` (pair sum) via `m2`'s correction flag | 0.027 | **0.061** | 0.0001 → **0.025** (~30×) |

Noise floor for a single-sample 3329-way pick at N=30001 is ≈ 0.023, so the
value model barely clears it while the flag model clears it decisively.

## 2. Reverse-engineering the hardware pipeline

Blind scanning of all 1500 samples fails (ghost peaks: guesses equal to powers
of two or `R` degenerate the model into the *public* input, which leaks on its
own). The fix was to locate leaks with **zero-guess, fully public quantities**:

- `k1[j] = (u[2j]+u[2j+1]) mod q` correlated against the trace → a clean peak per
  iteration (`code/k1_scan.py`), linear-fit (`code/fit_period.py`) to
  **`sample(j) ≈ 4.0006·j + 593.33`** (`k1_fit.npy`).
- raw `u[idx]` likewise → **`sample(idx) ≈ 1.995·idx + 40.48`**
  (`code/u_scan.py`, `code/fit_u.py`, `u_fit.npy`).

This exposes three pipeline phases:

| Phase | Work | Samples |
|---|---|---|
| 1 | all `m0,m1` Montgomery products, densely pipelined (~2.3 samp/mult) | ~0–590 |
| 2 | per-iteration combine `k0,k1,k2,m2` (~4 samp/iter) | ~593–1101 |
| 3 | output write-back `OUT[2j],OUT[2j+1]` | ~1101–1500 |

## 3. Pair-sum recovery `k0[j] = s[2j]+s[2j+1]`

Single-guess (3329-candidate) CPA on `m2 = Montgomery(k0, k1[j])`'s correction
flag at `round(k1_loc(j)+1)` (`code/folded_recover.py`, `fold_k0`). With the flag
model the split-half consistency check finally behaves like a real filter:
**93/128 iterations** pass (vs 1/128 for the value model).

## 4. Splitting each pair into its two coefficients — the breakthrough

The earlier pass declared the individual split "unresolvable." Three moves
overturned that:

1. **Attack the odd coefficient.** A full leak census at the known `j=0`
   (`code/census.py`) showed `m1`'s correction flag (odd coeff, at the `a1` load,
   samples 41–43) leaks at ρ ≈ 0.039 — clearly above the 0.023 floor — while the
   *even*-coefficient routes (`m0`, `k2`) sit at noise. The even coefficient then
   comes free: `s_even = (k0 − s_odd) mod q` (`code/split_crosscheck.py`).
2. **Combine marginal leaks instead of filtering harder.** Once `k0[j]` is known
   the pair has a single unknown `t = s_even`, so every intermediate is a
   deterministic function of `t`. Score each candidate by the **sum of squared
   correlations** across all its leak points (`m1` at 41–43, `m0` at 58, `k2` at
   577). Validated on `j=0` (recovers 838/2478), split-half consistent on
   **74/93** pairs (`code/combined_score.py`).
3. **The secret has period 128: `s[i] = s[i+128]`.** The recovered values
   collided exactly at `j ↔ j+64`, and this is not an artifact — the public
   inputs do *not* repeat (`U[:,i] == U[:,i+128]`: 0/128 columns), yet `j` and
   `j+64` recover identical values from well-separated trace samples, and `j=64`
   independently reproduces the hint. So `j` and `j+64` are **two independent
   attacks on the same unknown**.

**Folding `j` with `j+64`** (`code/folded_recover.py`) doubles the leak points
and SNR (the `j=0` margin tripled, 0.0019 → 0.0063), giving **51/64 base pairs**
and, after unfolding the period, **204/256 coefficients**. The key and tiers are
assembled by `code/build_key.py`.

## 5. Confidence tiers

Produced by `code/build_key.py` from `folded_recover.json` + `combined_score.json`:

- **Tier 1 (27 base pairs / 108 coeffs):** folded split-half consistent *and* the
  two independent single-pair recoveries (`j=b`, `j=b+64`) both high-confidence
  and in exact agreement.
- **Tier 2 (24 / 96):** folded split-half consistent only.
- **Tier 3 (13 / 52):** unresolved — see §6.

Per-point margins are small (~0.002–0.009 throughout); the result works by
*stacking independent evidence*, not because any single leak is clean.

## 6. The last 13 pairs — five methods, all at the noise floor

The 13 unresolved pairs split into two modes: 8 where the pair-sum `k0` is the
weak link (`b = 6,10,12,22,24,32,43,61`) and 5 where `k0` is trusted but the
split won't separate (`b = 4,33,38,49,58`). Every method below recovered **zero**
additional pairs. Scripts in `code/last13/`, results in `results/`.

| Method | Script | Target | Outcome |
|---|---|---|---|
| Trace jitter / alignment | `align_diag.py` | all | **0 shift** — traces already clock-aligned; nothing to fix |
| `m3` flag/value + `OUT[i]` carry | `calib_m3.py`, `calib_m3_ref.py`, `calib_m3_ref2.py` | both | **Dead.** The challenge PDF fixes `ω` as the Kyber reference twiddle table (not printed, but a known constant). Tested directly on known pairs with every table form (raw `17^brv(k)`, Montgomery `·2^12` and `·2^16`, `·R⁻¹`) and every model (`m3` flag, `m3` value, `OUT[i]` value, `OUT[i]` carry): **all at the noise floor** (0–2/32 hits = chance). `m3` carries no usable signal in this capture, regardless of `ω`. |
| Widened/folded `m2`-flag | `improve_k0.py` | 8 `k0`-weak | **0/8** — halves pick unrelated values, margins 1e-5…4e-3 |
| Widened split + Phase-3 borrow flag `tmp=m2−k2<0` | `split_wide.py` | 5 `k0`-good | **0/5** — margins 3e-5…1e-3 |
| `m2`-value Hamming-weight | `k0_hw.py` | 8 `k0`-weak | **0/8** — disagrees even with the flag model (pure noise) |
| Profiled per-value template (LRA) trained on the 51 recovered pairs | `template_attack.py` | all 13 | **0/13** — training R² sits at the overfitting floor (`q/n ≈ 0.0011`) for every split event; a fully learned model finds no signal |

**Conclusion (end of round 1).** The 13 pairs were not "untried" — they sat at
the noise floor on every channel tried so far: `m2`-flag/value for the sum;
`m1`/`m0`/`k2`/borrow for the split; and `m3`/`OUT[i]` (tested with the correct
known Kyber `ω` table, confirmed dead). §7 picks two of these 13 back up with a
refined method and recovers them; the other 11 remain at the floor.

## 7. Round 2 — joint channels + a calibrated null recover 2 more pairs

Round 1 tested the `m2`-flag (`improve_k0.py`) and `m2`-value Hamming weight
(`k0_hw.py`) **separately** for the 8 `k0`-weak pairs, and judged "signal or
noise" by eyeballing the top-two margin — exactly the failure mode where a
lone best-looking candidate can be a ghost peak. `code/round2/joint_k0_test.py`
fixes both:

1. **Pool both channels into one statistic.** Sum of squared correlations from
   the flag model *and* the HW model together (folded over `b`, `b+64`), so
   sub-floor evidence in each can reinforce instead of being discarded alone.
2. **Calibrate a null instead of reading margins by eye.** The identical
   pipeline is run on all 64 base pairs with the trace window shifted hundreds
   of samples away from any real timing location (no causal link to the
   computation) — 192 samples of what "pure noise" produces as its best-of-3329
   score (`p95≈0.0069, p99≈0.0075, max≈0.0078`). Validated with a positive
   control: all 6 known-good pairs tested this way score 0.010–0.028 (well
   clear of the null) and reproduce ground truth exactly.

Judged against that null, the 8 pairs split cleanly: `b = 6, 12` sit right at
the ceiling (just above p99, but *below* the null's own observed max — not
distinguishable from noise); `b = 22, 24, 43, 61` are flatly sub-floor; `b = 10,
32` clear the null's **absolute max**, not just a percentile.

**Independent cross-check, not just the joint statistic.** For `b = 10, 32`,
the *unfolded* single-iteration recoveries at `j=b` and `j=b+64` — different
public inputs, different trace samples, no shared statistic — were computed
separately (`code/round2/verify_b10.py`) and **agree exactly**: `j=10`/`j=74`
both give `k0=940`; `j=32`/`j=96` both give `k0=808`. Two independent 3329-way
picks landing on the same value by chance is ≈0.03% each; getting this for 2
of 8 tested pairs by chance is ≈2.5×10⁻⁶ — the same false-positive argument
that calibrated Tier 1 in round 1. The splits for both (`s_even=1476,
s_odd=2793` for `b=10`; `s_even=2452, s_odd=1685` for `b=32`) were *already*
split-half consistent in `folded_recover.json` from round 1 — this round only
needed to independently re-confirm `k0`. Both are promoted to Tier 1
(`code/round2/promote_key.py` → `final_key_v4.json`, `key_guess_v4.csv`).

The other 6 (`b = 6, 12, 22, 24, 43, 61`) show **no** such agreement between
their unfolded legs — confirmed noise, not just untested. **11 base pairs (44
coefficients) remain unresolved**: `4, 6, 12, 22, 24, 33, 38, 43, 49, 58, 61`.
The same four extra angles from round 2 (finer periodicity, input anomalies, the
small-norm/inverse-NTT algebraic constraint, a formula-alignment check — see
`code/round2/README.md`) found nothing further on these 11; more capture data
remains the only lever beyond this point.

---

## 8. Round 3 — a matched-filter detector recovers one more pair (212 → 216)

Rounds 1-2 scored each correction-flag channel at its single best trace column.
The flag event is not one sample wide (~4 samples/iteration), so a single column
discards SNR. Round 3 (`code/round3/`) swaps the single-sample correlation for
the **matched filter** — the SNR-optimal linear detector for a known-shape
signal in noise: learn the flag's leakage shape `tau` over a ±3-sample window
from the 212 already-recovered coefficients, project each trace window onto
`tau`, and correlate the public-input-predicted flag against that projection.
Nothing else changes — same public-input flag model, same period-128 fold, same
independent-leg gold standard, same calibrated null.

- **`b=43` → Tier 1.** The matched-filter `k0` legs agree (`j=43, j=107 →
  k0=3293`, the value round 1 had but could not confirm), the null gives 0/20
  false agreements, and the `m1` split legs independently agree (`s_odd=984`,
  `s_even=2309`), with the round-1 fold split already split-half consistent.
  Both channels cross-validate → promoted by `code/round3/promote_v5.py` into
  [`results/final_key_v5.json`](results/final_key_v5.json). **216/256.**
- **`b=12` pair-sum confirmed** (`k0=3324`, legs agree, null-calibrated), but
  its split does not cross-validate, so it stays Tier 3 with `s_even + s_odd ==
  3324` recorded as a constraint rather than a full recovery.
- The other stuck pairs show **no** leg agreement even under the optimal
  detector (including the full `m0+m1+k2` matched-filter split, all split-half
  inconsistent). When the SNR-optimal detector plus the period twin still finds
  nothing, the remaining 10 pairs (40 coefficients: `4, 6, 12, 22, 24, 33, 38,
  49, 58, 61`) are a **data limit, not a modelling one** — true correlation
  ~0.015 under a ~0.023 floor needs ~2.3× more traces (~70k vs 30,001). More
  capture data is the only remaining lever.

---

## Repository layout

```
.
├── README.md                    ← this document
├── code/
│   ├── _paths.py                ← resolves the data dir (env KYBER_DATA, default code/data/)
│   ├── convert_data.py          ← CSVs → U.npy, T.npy
│   ├── u_scan.py, fit_u.py      ← Phase-1 load schedule  → u_fit.npy
│   ├── k1_scan.py, fit_period.py← Phase-2 schedule        → k1_fit.npy
│   ├── census.py                ← per-sample leak census at j=0 (justifies the model)
│   ├── split_crosscheck.py      ← shows m1(odd) leaks, m0(even) is noise
│   ├── combined_score.py        ← single-pair multi-checkpoint split (74/93)
│   ├── folded_recover.py        ← MAIN pipeline: j⊕j+64 fold → 204/256
│   ├── build_key.py             ← assembles final_key_v3.json + tiers
│   ├── data/                    ← u_fit.npy, k1_fit.npy + result JSONs; U/T.npy gitignored
│   ├── last13/                  ← round 1's five extra attacks on the unresolved pairs (§6)
│   └── round2/                  ← round 2 (§7): joint k0 test, independent cross-check,
│                                   key promotion, plus 4 dead-end pathways (own README)
└── results/                     ← JSON/CSV snapshots of every recovery run
    ├── final_key_v3.json        ← round 1 answer (204/256) — kept for history
    ├── final_key_v4.json        ← CURRENT answer: s[256], tiers, hint_ok, period_128 (212/256)
    └── key_guess_v4.csv         ← the current answer as a flat CSV

```

## How to run

From the repository root:

```bash
export KYBER_DATA=$PWD/code/data
python code/convert_data.py /path/to/csv_dir   # once: builds U.npy, T.npy (~210 MB, gitignored)
python code/folded_recover.py                   # main recovery → folded_recover.json
python code/build_key.py                        # → final_key_v3.json, key_guess_v3.csv (204/256)
python code/round2/joint_k0_test.py              # joint channel + calibrated null → joint_k0_test.json
python code/round2/verify_b10.py                 # independent j vs j+64 cross-check
python code/round2/promote_key.py                # → final_key_v4.json, key_guess_v4.csv (212/256)
python code/round3/matched_filter.py             # matched-filter detector → matched_filter.json
python code/round3/promote_v5.py                 # → final_key_v5.json, key_guess_v5.csv (216/256)
```

`u_fit.npy` / `k1_fit.npy` are committed, so the schedule scans
(`u_scan`/`k1_scan` + `fit_*`) only need re-running to reproduce them from
scratch. Everything reads/writes the one directory `$KYBER_DATA`.