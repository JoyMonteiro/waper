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

**Impossible jumps, after the movies** (`scripts/impossible_jumps.py`, `jumps.txt`; October 2024, 6-hourly). Joy: *"clearly, how we track is itself an issue, given how much tracks jump meridionally as well as move westward. neither of this happens, so
clearly the tracking is merging different wavepackets"*. A step is impossible if the track goes more than 500 km west or more than 1000 km north or south in 6 h. The label changed peaks if there was a maximum within 500 km of the new place one step
before, or within 500 km of the old place one step after.

| | position | one-to-one overlap | many candidates |
|---|---|---|---|
| zonal: impossible steps | 6 of 631 | 21 of 614 (movie) | 28 of 693 |
| ... tracks of 24 h or more with one | 6 of 30 | 11 of 31 | 10 of 30 |
| ... two peaks were there at once | 1 | 11 | 17 |
| monogenic: impossible steps | 9 of 758 | 33 of 767 | 36 of 852 (movie) |
| ... tracks of 24 h or more with one | 7 of 36 | 15 of 38 | 15 of 42 |
| ... two peaks were there at once | 0 | 11 | 19 |

- **Overlap makes three to five times as many impossible steps as linking by position,** which has a speed limit. In a third to three fifths of them (11 of 33 to 17 of 28) the label demonstrably went from one peak to another that existed beside it.
- In the rest one maximum vanished and another appeared elsewhere in the same region. Whether those are two packets is not shown. Maxima below 2.5 m/s of persistence are not seen here.
- **Correction to `2026-12-26-candidate-tracks.md` and `2026-12-26-overlap-monogenic.md`:** the drop in breaks per 100 days that overlap gave on ERA5 (1.48 to 0.37 zonal) is partly bought with such jumps. The recommendation of one-to-one overlap for continuing
  a track is withdrawn. The benchmark did not show this; a count of impossible steps belongs beside its scores.

## Decisions

None.

## Next

Continue a track only to a peak that energy could have reached; record overlap as a connection, never as a continuation. Treat a vanished piece as absorbed, not ended: record who took over its area. Compare the number of pieces that vanish per day for the envelope along streamlines, if Joy approves u and the transform.
