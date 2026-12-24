# 2026-12-24 — weighting v by cos(latitude)

## Question

Joy: packets near the pole get more weight than their importance deserves; should the field be weighted by the cosine of
latitude? This revisits two choices in the plan: no input taper (§3.6) and no cos φ correction (§4.2, C2).

## Setup

- `PYTHONPATH=.:scripts python scripts/probe_cosine_weight.py --part pole|april|scenes|zoo`; the movie is
  `scripts/movie_fields_april.py`. Trials outside the package; no default, bar or scene changed.
- v is multiplied by cos φ / cos 45° (or its square root) before the amplitude. The division, fixed before the first run,
  keeps the 14 m/s floor and 5 m/s persistence as they are at 45°N. The floor is then worth 28 m/s of v at 69°N and 11 m/s at 25°N.
- "Divided back", added after seeing the other runs: the filter sees v cos φ, and the amplitude is divided by the same factor.

## Artifacts

`datasets/figures/2026-12-24-cosine-weight/{pole,april,scenes,zoo,back-*}.txt`, `tracks.png`, `tracks.mp4` (git-ignored).

## Findings

**1. In April 2011 the weight does what was asked (measurement).** Share of marker hours, total band:

| | 20–45°N | 45–60°N | 60–76°N |
|---|---|---|---|
| area of 20–75°N | 0.58 | 0.25 | 0.16 |
| as now | 0.47 | 0.29 | 0.24 |
| × √cos φ | 0.55 | 0.26 | 0.20 |
| × cos φ | 0.66 | 0.27 | 0.07 |

With cos φ the two packets at 71–74°N (11, 16) go, and packets of 24 h or more at 45°N or south rise from 9 to 12. Packets farther
north are followed less: 2 (67°N) for 71% of its hours, 3 (56°N) 56%, 7 (56°N) 79%.

**2. It does not repair the zonal field.** 5 of the 15 total-band packets are still lost (7 without the weight), among them 19, 20
and 23. Identity: the weight is constant along a latitude circle, so it only multiplies the zonal amplitude and cannot return waves with k > 11.

**3. On the zoo it costs more than it gains.**

| | IDF1 (≥ 0.85) | POD (≥ 0.90) | FAR (≤ 0.20) | found at 30–40°N | found at 60–70°N | scenes, of 56 |
|---|---|---|---|---|---|---|
| zonal | 0.81 | 0.90 | 0.14 | 0.89 | 0.96 | 48 |
| zonal × cos φ | 0.74 | 0.82 | 0.24 | 0.90 | 0.71 | 45 |
| total band | 0.62 | 0.87 | 0.25 | 0.83 | 0.89 | 44 |
| total band × √cos φ | 0.60 | 0.87 | 0.29 | 0.82 | 0.89 | 43 |
| total band × cos φ | 0.52 | 0.83 | 0.41 | 0.86 | 0.80 | 41 |
| total band, divided back | 0.62 | 0.89 | 0.27 | 0.84 | 0.95 | 43 |

Two effects, not separated here: high-latitude packets fall below the floor, which the truth of the zoo counts as a miss although it is
the purpose of the weight; and more false tracks, which is a cost whatever one thinks about importance (conjecture: low-latitude noise is raised
by up to 1.3).

**4. The polar packets are not an artefact of the vector component (test; it went against the expectation).** Flow across the pole
without any wave, v = 40 cos λ m/s, gives the total band 17.6 m/s at 75°N and exactly 0 if the filter sees v cos φ. But with "divided back",
which removes this signal, packets 11 and 16 stay (94–95% of their hours) and so does the share at 70–76°N (0.10). In this week they are
real, large-scale v near 75°N. cos φ removes them because it lowers them below the floor.

## Decisions

None.

## Next

Joy: whether importance should decide what is tracked (weight before the markers) or how packets are ranked and summarised
(weight applied to the finished tracks). The second leaves detection and all scores unchanged. A lower `marker_lat_max` is a third way
to drop 11 and 16; not tried.
