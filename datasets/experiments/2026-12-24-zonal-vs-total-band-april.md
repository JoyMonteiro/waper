# 2026-12-24 — zonal against total-band packets, 12–18 April 2011

## Question

If the zonal field (k 3–11) becomes the working choice, which real packets does it lose or cut short? The expectation,
stated beforehand, was: tilted ones, mostly in the subtropics.

## Setup

- `PYTHONPATH=.:scripts python scripts/compare_fields_april.py OUTDIR`, then `scripts/fig_fields_april.py OUTDIR`.
- `forecast_bust_hourly.nc`, NH, 1°, hourly. `Waper.track_packets` with its defaults (20–75°N, T21, 24 h, floor
  14 m/s) on both fields. The total band (n 4–24) is a trial, not in the package.
- The rules (packet, followed, lost, cut short, broken, kept) are in the docstring of the first script and were written before
  the first run. In short: a packet is a total-band track of 24 h or more; at each hour it is followed if a zonal marker
  is paired with it within 1500 km. The band test and the split at 45°N were added after seeing the result.
- There is no truth. The total band makes more false tracks on the zoo (FAR 0.25 against 0.14).

## Artifacts

`datasets/figures/2026-12-24-april-fields/{stdout,bands}.txt`, `tracks.png`, `maps.png` (git-ignored).

## Findings

**1. The zonal field loses or cuts short 10 of 15 packets, and most of those south of 45°N (measurement).**

| Total-band packets, by median latitude | kept | broken | cut short | lost |
|---|---|---|---|---|
| 45°N and south (9) | 1 | 1 | 2 (12, 17) | 5 (10, 18, 19, 20, 23) |
| north of 45°N (6) | 0 | 3 | 1 (7) | 2 (11, 16) |

It has a marker for 41% of the marker hours at 20–45°N and 70% at 45–70°N. Where it has none south of 45°N, the
amplitude is mostly above 14 m/s, but the place belongs to a neighbouring marker. With pairs within 1000 or 2000 km there are still 7
lost and 3 cut short.

**2. The cause is short waves, not tilt (band test).** The lost and shortened packets south of 60°N lean by 5–13°
(median), except packet 23 (36°). Median smoothed amplitude (m/s) at their markers when parts of the total band are taken out:

| Packet | n 4–24 | without k < 3 | without k > 11 | zonal field |
|---|---|---|---|---|
| 17, Atlantic 30°N | 35.6 | 31.3 | 26.8 | 20.4 |
| 12, Mediterranean | 32.3 | 29.4 | 23.9 | 20.1 |
| 20, central Asia to 25°N | 25.8 | 25.0 | 14.5 | 15.1 |
| 18, Japan | 25.1 | 23.4 | 18.3 | 16.4 |
| 19, Mediterranean | 22.0 | 21.4 | 17.1 | 17.3 |
| 10, southern US to Caribbean | 27.2 | 22.9 | 21.9 | 19.0 |
| 11, 16, Arctic Canada | 27 | 9, 5 | 27 | 9, 5 |

A fixed zonal wavenumber is a different length at each latitude: k = 11 is 3000 km at 35°N and 1800 km at 60°N. So the
zonal field drops waves in the subtropics that it would keep farther north. n ≤ 24 is about 1650 km everywhere. For packet 10 both
ends of the band matter. 11 and 16 are the opposite case: zonal waves 1–2 at the 75°N edge, which is no
loss for tracking wave packets (judgement).

**3. The other way round**, 14 zonal packets: 7 kept, 2 broken, 5 cut short, none lost. One of the five (5, at 38°N, 90–110°E) has
an amplitude of 18 m/s where |v| does not exceed 16 m/s within 1000 km.

**4. Neither field gives smooth tracks here.** Moves of more than 1000 km between markers, always across a gap of
3–12 h: 7 zonal (908 marker hours), 6 total band (1409).

**5. Joy's reading of six packets, and what goes with it (post hoc).** 10, 12 and 17 are reasonable; 18, 19 and 20 look least like
RWPs (`assessments/2026-12-24.md`). `scripts/describe_april_packets.py FIELDS_DIR` (output `describe.txt`), medians over marker hours:

| Packet | Joy | crests in a row over 10 m/s | amplitude n 4–24, m/s | zonal amplitude, m/s | amplitude × cos φ / cos 45°, m/s |
|---|---|---|---|---|---|
| 10 | reasonable | 5 | 27.2 | 19.0 | 33.9 |
| 12 | reasonable | 4 | 32.3 | 20.1 | 32.2 |
| 17 | reasonable | 4 | 35.6 | 20.4 | 42.4 |
| 18 | least like an RWP | 6 | 25.1 | 16.4 | 25.7 |
| 19 | least like an RWP | 5 | 22.0 | 17.3 | 23.2 |
| 20 | least like an RWP | 3 | 25.8 | 15.1 | 28.3 |

- The number of crests does not separate the two groups. This also corrects "mostly one trough and one ridge" under Limits: that was
  read from the maps, and the count does not support it.
- Strength does, by 1.4 m/s unweighted and 3.9 m/s with the weight applied to the finished tracks. Of the 15 packets the
  weight also ranks 11 and 16 (71–74°N) last, but puts 2 (67°N) and 7 (56°N) just below 20.
- This is weak evidence: three against three separate perfectly by chance once in 20 for a given measure and direction, and several measures
  were looked at. No threshold should be set from it.

## Limits

- One week, 15 packets. It shows what is lost, not how often.
- The lost packets south of 45°N are mostly one trough and one ridge (`maps.png`). Whether these are wave packets or
  cut-off lows and short-wave troughs is a judgement, and the comparison cannot make it.

## Decisions

None. The amplitude field is Joy's.

## Next

Joy's reading is in (finding 5) and it is mixed: the zonal field loses three reasonable packets, the total band keeps three doubtful ones.
To test on packets not used here: does the weighted strength of finished total-band tracks separate RWPs from the rest?
