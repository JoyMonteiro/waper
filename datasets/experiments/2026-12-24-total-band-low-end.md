# 2026-12-24 — where the total-band field should start, and removing slow planetary waves (exploration)

## Question

Joy asked why the trial band n 6–24 leaves out wavenumber-4 packets, which the real atmosphere has.
Can the total-band field (v limited in total wavenumber n, then the analytic signal in longitude)
keep n 4–24 without the false tracks it makes on the zoo, by first removing the slowly varying part
of zonal waves 1–3?

## Setup

- Everything after the amplitude field is that of `Waper.track_packets`. No default, bar or scene
  was changed. Development data only: zoo seeds 0–99, judged scenes (without the 0.25° ones), April 12–18
  2011, ERA5 NH November–December 2024. The sealed zoo was not run.
- Slow part: running mean over W of zonal waves 1–3 of v, subtracted from v before the amplitude.
- The four criteria of the slow-part test were written in the script before its first run. The
  follow-ups were chosen after seeing it.
- `PYTHONPATH=.:scripts python scripts/{probe_band_low_end,probe_slow_planetary,probe_slow_planetary_followup}.py`

## Artifacts

`datasets/figures/2026-12-24-slow-planetary/{scenes,packets,real,followup}.txt` (git-ignored).

## Findings

**1. n 6–24 weakens long packets, most in the subtropics.** Zonal wavenumber k is about
n = k / cos(latitude). A 35 m/s wavenumber-4 packet has a central amplitude (after T21) of 31.2, 32.6 and
33.3 m/s at 35, 50 and 60°N with n 4–24, and 25.0, 28.0 and 30.9 m/s with n 6–24. Its only advantage was
the zoo score.

**2. The false tracks of n 4–24 come from zonal waves 1–3 of the synthetic noise (counterfactual).**
Taking those out of the noise alone cuts false tracks from 104 to 2 and lifts IDF1 from 0.82 to 0.95.

**3. Removing the slow part of zonal waves 1–3 fails: it also removes part of the packets.**

| window | zoo IDF1 / POD / FAR (a) | scenes passed (b) | moving k 4 packet, 51°N (c) | moving packet tilted 60° (d) |
|---|---|---|---|---|
| none | 0.82 / 0.96 / 0.16 | 44/56 | 32.8 m/s | 27.1 m/s |
| record mean | 0.84 / 0.96 / 0.13 | 45/56 | 32.4 | 24.9, **miss** |
| 10 days | 0.87 / 0.96 / 0.09 | 45/56 | 33.7 | 24.1, **miss** |
| 5 days | 0.89 / 0.95 / 0.04 | 46/56 | 31.8 | 22.8, **miss** |
| 3 days | 0.90 / 0.96 / 0.02 | 45/56 | 27.1, **miss** | 21.7, **miss** |
| waves 1–3 entirely | 0.91 / 0.93 / 0.01 | 45/56 | 21.6, **miss** | 18.4, **miss** |

Mechanism: a packet of zonal wavenumber 4 is short enough to contain zonal waves 1–3. At a fixed
longitude its wave k oscillates with a frequency proportional to k c_g − 4 (c_g − c_p), which is zero at
k = 4 (1 − c_p/c_g). So part of a moving packet is stationary, and a time mean cannot tell it from a planetary wave.
Criterion c used S04's speeds (20 and −6 m/s), for which that k is 5.2, outside 1–3. This was a lenient
choice. With c_g = 22 and c_p = 8 m/s it is 2.5, and the 10-day window takes the packet from 32.8 to
24.7 m/s. Packets that do not move lose the same as with waves 1–3 removed entirely (33.2 to 21.9 m/s).

On real data the share of strong extrema of v (≥ 20 m/s) with amplitude below half of |v| rises from
6.6% to 23% (April 2011) and from 9% to 24% (Nov–Dec 2024) with the 10-day window. This does not
separate packets that are damped from extrema that belong to planetary waves.

**4. The zoo has more, and faster, zonal waves 1–3 than real v (measurement).** Share of the variance of
v at 20–80°, packets included:

| | waves 1–3 | of which slower than 10 days |
|---|---|---|
| zoo | 29.8% | 8.9% |
| Nov–Dec 2024 | 20.6% | 13.8% |
| April 12–18 2011 (7 days, so "slow" is poorly defined) | 16.8% | 13.2% |

**5. (Superseded the same day by `2026-12-24-zoo-noise-recalibration.md`: this does not hold once the whole
spectrum is matched.) With that share brought near the real one, n 4–24 meets the zoo bars with no filter.** Only
the variance of waves 1–3 of the noise was changed:

| factor | share of waves 1–3 | IDF1 | POD | FAR |
|---|---|---|---|---|
| 1 (the zoo) | 30% | 0.82 | 0.96 | 0.16 |
| 0.61 | 22% | 0.89 | 0.96 | 0.08 |
| 0.48 | 19% | 0.90 | 0.96 | 0.05 |

The noise kept its 36 h memory, while real waves 1–3 are slower. Unknown: whether slow planetary
waves make lasting false tracks. S29, which has stationary ones, still misses with n 4–24.

## Decisions

None. Changing the zoo's noise after a failed gate is a change to a frozen scene, and Joy's to make.

## Next

Joy: the field, and whether the zoo noise should be recalibrated to real data. Not run: the metamorphic
suite and waves with east–west crests on the total-band field.
