# 2026-12-27: where should each envelope be cut?

Exploration, no marks. Joy: *"look at the thresholds for each envelope -- you don't want envelopes in areas with low amplitude"*.

## Question

14 m/s was taken over from Souders et al. How much of 20-75N does it cover in our envelopes, and which cut separates the packets?

## Setup

`scripts/envelope_thresholds.py`: 6-hourly ERA5 at 1 degree, April-November 2024 and December 2013. For each cut from 10 to 40 m/s: area above it, number of connected regions, widest region (median). Smoothed: T21 and 24 h mean. Raw: neither. No tracks.

## Artifacts

`datasets/figures/2026-12-27-envelope-movies/thresholds.txt` and `thresholds_201312.txt`.

## Findings

**14 m/s is too low for both envelopes: it leaves one belt around the hemisphere.** Medians and means over the steps:

| | area above 14 m/s | widest region at 14 m/s | cut with most separate regions | area | widest |
|---|---|---|---|---|---|
| zonal, smoothed, Apr-Nov 2024 | 38% | 341 deg | 20 m/s (4.3 regions) | 20% | 148 deg |
| monogenic, smoothed, Apr-Nov 2024 | 44% | 340 deg | 20-22 m/s (4.7) | 18-22% | 123-154 deg |
| zonal, raw, December 2013 | 57% | 357 deg | 20 m/s (6.4) | 34% | 165 deg |
| monogenic, raw, December 2013 | 66% | 360 deg | 24 m/s (6.4) | 30% | 129 deg |

- Below that cut regions grow together, above it packets are lost. The count is flat within 2 m/s of it.
- The two envelopes need different cuts: the monogenic one is higher everywhere.
- Even at that cut one region spans 120-165 degrees, so it still holds several packets. A cut does not replace a limit on how far a track may move.

**What the papers do**

| | cut | how it was chosen |
|---|---|---|
| Souders et al. 2014 | 14 m/s on the T21, 24 h envelope along streamlines | hand-tracked January 2010: at 10-12 m/s false merges and false detections, at 20 m/s 7 of 15 packets missed. They call it subjective |
| Valsangkar et al. 2019 | value near the knee of "number of regions against cut" | from the curve, section 3.1 |
| Pandey et al. 2020 | 30 m/s on ridge and trough maxima of v | where the statistics of four winters level off (30-40) |
| Ghinassi et al. 2018 | no number found in the text we have | the paper is a diagnostic, not a tracker |

Souders' 14 m/s does not carry over: they report that the envelope along the flow is lower than the one along latitude circles, near blocks and to a lesser extent throughout the storm tracks. Their warning at 20 m/s (packets missed) stands and has to be checked.

## Decisions

None. The rule is proposed in `superpowers/plans/design/2026-12-27-winter-tracking-design.md`.

## Next

The plan above.
