# 2026-12-27: why do tracks break in hourly data, when the energy has hardly moved?

Exploration, no marks. Joy: *"I also don't understand why tracking is difficult in hourly data, the energy should have hardly moved..."*

## Question

At 12 m/s energy moves 43 km in an hour, less than half a 1 degree cell. Does the envelope stay in place from hour to hour, and if so, what breaks the tracks?

## Setup

October 2024, NH, ERA5 at 1 degree. The envelopes (maxima and their basins above 14 m/s) of the zonal and the monogenic field, T21 and 24 h mean, taken before any linking. Step k against step k + 1 h, and every 6 h. Two envelopes continue one another if each
shares most area with the other. Overlap: shared area over the area of both together. `scripts/hour_to_hour.py`.

## Artifacts

`datasets/figures/2026-12-27-envelope-movies/hour_to_hour.txt`. In the same folder two movies of the same month (`scripts/movie_envelopes.py`): zonal with one-to-one overlap, monogenic with many candidates, 6-hourly.

## Findings

**The envelopes stay in place. What changes is how they are cut into pieces.**

| | zonal, 1 h | zonal, 6 h | monogenic, 1 h | monogenic, 6 h |
|---|---|---|---|---|
| overlap with the next step, median | 96% | 79% | 97% | 80% |
| continue one to one | 98.3% | 90.8% | 98.1% | 90.3% |
| peak moves, median | 44 km | 237 km | 0 km | 216 km |
| **pieces that vanish, per day** | **2.6** | 2.3 | **3.5** | 3.0 |
| peaks that jump more than 1000 km, per day | 1.1 | 1.3 | 1.5 | 1.7 |

- **The time step does not matter for the losses:** about as many pieces vanish per day at 1 h as at 6 h. With about 6 envelopes at a time (zonal), 2.6 a day is a change of identity every 2 to 3 days for each.
- **Where a piece vanishes in an hour, the energy is still there:** 98% (zonal) and 99% (monogenic) of its area lies inside an envelope in the next hour, and its amplitude is 23 to 24 m/s (medians). It stood only 2.7 m/s above the saddle to its
  neighbour. A maximum is dropped below 2.5 m/s, so a value near that is partly built in; the area and the amplitude are not.

**Reading (mechanism, from one month).** Links from hour to hour are nearly certain. Tracks end because two maxima on one broad region merge or fall below the persistence threshold, and the region is then cut differently. No linking rule can repair that by itself.

**Not tested:** how many of these cuts come from taking the envelope along latitude circles, which Souders et al. gave as the reason for wrong splits at broad ridges.

## Decisions

None.

## Next

Treat a vanished piece as absorbed, not ended: record who took over its area. Compare the number of pieces that vanish per day for the envelope along streamlines, if Joy approves u and the transform.
