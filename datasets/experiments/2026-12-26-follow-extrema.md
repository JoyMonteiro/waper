# 2026-12-26: can every ridge and trough maximum be followed hour by hour, and do motion vectors help?

## Question

Joy: *"Follow each in time using motion vectors?"* This asks whether the first step of a "keep everything, decide last" design works.

## Setup

ERA5, 12–18 October 2024 (a week already used), hourly, 1°, 20–80°N. Every maximum of v and of −v, no smoothing, no threshold. A maximum continues as the closest one of the same sign, with or without
first moving it with the motion vector of the wind pattern around it (least squares under a 300 or 600 km Gaussian window). Exploration: one week, no pass mark, no null.

## Artifacts

`scripts/follow_extrema.py` (1 min); output in `datasets/figures/2026-12-26-follow-extrema/` (git-ignored).

## Findings

**Vectors help across gaps, not from hour to hour. Following single maxima is not reliable either way.**

| Step | Matches the vectors change | There, the vector's match is closer in strength |
|---|---|---|
| 1 h | 1.4% | 55% |
| 3 h | 9.6% | 60% |
| 6 h | 22.5% | 62% |
| 12 h | 41.2% | 62% |

- There are 294 maxima an hour, 80 of them of 20 m/s or more. At 1 h, 82% match one-to-one with or without vectors.
- Maxima of 20 m/s or more, 12 h apart: one-to-one matches within 200 km rise from 19% to 43% with vectors.
- Tracks that ever reach 20 m/s last a median of 3 h. Only 28% (without vectors) and 29% (with) of their hours are in tracks of 24 h or more.
- 300 and 600 km give nearly the same result. Strong maxima move at a median of 34 km/h.
- **Likely cause, not tested:** maxima appear and vanish inside one ridge. Valsangkar et al. (2019, section 2.3) link whole regions, not centres.

## Decisions

None by Joy yet.

## Next

`superpowers/plans/design/2026-12-26-ridge-trough-track-graph-design.md` proposes following regions and tests that first.
