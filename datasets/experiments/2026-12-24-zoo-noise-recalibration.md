# 2026-12-24 — the zoo's noise recalibrated to ERA5; baselines re-run

> The zoo changed again later the same day: its packets now lean (`2026-12-24-hybrid-band-tilted-zoo.md`). The scorecards
> described here are at commit `14ec2ad`.

## Question

Joy decided on 2026-12-24, after Gate G2 failed, that the zoo's background noise be calibrated to ERA5
v of April–December 2024 and the baselines re-run. What should the noise be, and what changes?

## Setup

- **Calibration, fixed before any tracker ran on it** (`scripts/calibrate_zoo_noise.py`): v at
  300 hPa, 20–80°N, 6-hourly, zonal waves 1–15.
  - Spectrum: the noise in wave k is what remains of the ERA5 *share* of variance after the zoo's own
    packets are taken out, at the noise variance the zoo already had. The remainder is positive in
    every wave, so packets plus noise reproduce the ERA5 shares exactly (identity, by construction).
  - Memory: for each wave, the lag at which the lag correlation of its Fourier coefficient falls to 1/e.
- **Kept:** the noise level (3–6 m/s rms), its scale in latitude, the packets and their truth (bit for bit),
  and every scene outside the zoo. S27 keeps the old noise; S19 has none. No bar was changed.
- `python -m benchmarks.run --tracker {legacy,packets} --suite {synthetic,metamorphic}`, and `legacy`
  with the `visualize` settings, at `d745173`. The real-dev scorecards do not use the zoo and were not re-run.
- `PYTHONPATH=.:scripts python scripts/probe_zoo_noise_parts.py` for Findings 2 and 3.

## Artifacts

`benchmarks/baselines/*`; `datasets/figures/2026-12-24-zoo-noise/{calibration,parts}.txt` (git-ignored).

## Findings

**1. The old noise had too much variance in waves 1–3, too little in waves 8–15, and forgot the long
waves too fast (measurement).**

| zonal waves | ERA5 v | old noise | new noise | memory: old | memory: new |
|---|---|---|---|---|---|
| 1–3 | 19% | 49% | 28% | 36 h | 226, 137, 112 h |
| 4–7 | 47% | 44% | 36% | 36 h | 67–44 h |
| 8–15 | 34% | 7% | 36% | 36 h | 39–17 h |

**2. The zoo is now harder for the packet tracker and slightly easier for the legacy tracker.**

| development zoo, 314 packets | IDF1 (≥ 0.85) | track POD (≥ 0.90) | track FAR (≤ 0.20) | surplus | weld |
|---|---|---|---|---|---|
| legacy | 0.63 → 0.65 | 0.58 → 0.59 | 0.01 → 0.02 | 103 → 101 | 0.12 → 0.10 |
| legacy, `visualize` settings | 0.69 → 0.70 | 0.61 → 0.63 | 0 → 0 | 109 → 107 | 0.02 → 0.03 |
| packets (default, monogenic) | 0.69 → 0.62 | 0.82 → 0.80 | 0.09 → 0.14 | 281 → 322 | 0.01 → 0.03 |

The packet tracker's IDF1 is now below the legacy one. Scenes outside the zoo score identically: 22, 24 and 42 of
59 pass, G1 still holds and G2 still fails.

Metamorphic suite (three fixed scenes and zoo seeds 0–9; worst agreement, bar 0.95). M7 and M8 pass throughout:

| | M1 | M2 | M3 | M4 | M5 | M6 |
|---|---|---|---|---|---|---|
| legacy | 0.58 → 0.61 | 0.69 → 0.58 | 0.75 → 0.79 | 0.89 → 0.86 | 1.00 → 1.00 | 0.88 → 0.97 |
| packets | 0.82 → 0.85 | 0.36 → 0.52 | 0.85 → 0.83 | 1.00 → 1.00 | 0.71 → 0.55 | 0.81 → 0.84 |

The packet tracker misses the same five as before; the legacy tracker now meets M6.

**3. The expectation that led to this change was wrong.** The log of the same day
(`2026-12-24-total-band-low-end.md`, Finding 5) lowered only waves 1–3 of the noise and found that the
total-band field with n 4–24 then meets the zoo bars. That test also lowered the noise variance by about a
fifth. The calibration keeps the variance and moves it to waves 8–15, which the field lets
through. Counterfactual, total band n 4–24, equal variance:

| spectrum | memory | IDF1 | FAR | surplus |
|---|---|---|---|---|
| old | old | 0.82 | 0.16 | 86 |
| old | ERA5 | 0.80 | 0.16 | 88 |
| ERA5 | old | 0.65 | 0.24 | 214 |
| ERA5 | ERA5 | 0.66 | 0.24 | 189 |

The spectrum does it; the memory hardly matters.

**4. No amplitude field tried meets all three zoo bars; the zonal field misses by the least.**

| field | IDF1 | POD | FAR | packets never found |
|---|---|---|---|---|
| monogenic, n 4–24 (default) | 0.62 | 0.80 | 0.14 | 1 |
| zonal, k 3–11 | 0.845 | 0.93 | 0.12 | 6 |
| total band, n 4–24 | 0.66 | 0.90 | 0.24 | 2 |
| total band, n 6–24 | 0.74 | 0.90 | 0.13 | 0 |
| total band, n 4–18 | 0.72 | 0.88 | 0.18 | 7 |
| total band, n 4–15 | 0.77 | 0.82 | 0.12 | 26 |
| total band, n 4–12 | 0.72 | 0.62 | 0.08 | 88 |

Lowering the upper limit of n removes noise and packets together: zonal wave 9 is n ≈ 11 at 32°N and
n ≈ 21 at 65°N. An upper limit in zonal wavenumber, as in the zonal field, does not have that problem
(conjecture for why it does better; not tested). The zoo's packets have no tilt, so the zoo cannot
show the zonal field's weakness.

## Limits of the calibration

- The remainder counts as noise everything in ERA5 that the zoo's packets lack. Real packets with sharp troughs
  carry variance at short waves too, and that part is not noise. How much of waves 8–15 it is was not
  measured, and this is the part that makes the zoo harder.
- Only shares were matched. ERA5 has 163 m²/s² in waves 1–15 (months: 101–232), the zoo about 40: 20 from
  packets and 21 from noise.
- The noise does not propagate; real waves do.

## Decisions

- The recalibration is Joy's decision; the method is as stated above. It was not adjusted after the scores were seen.
- Zoo scores from before `d745173` cannot be compared with later ones. That includes the legacy
  sealed score of Phase 1 (IDF1 0.63), which was not re-run: one sealed run per phase.

## Next

Joy: the amplitude field. Untested idea: limit v in total wavenumber from below (n ≥ 4) and in zonal
wavenumber from above.
