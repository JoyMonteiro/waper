# 2026-12-13 — marker relocations: why the Task 0.2 tracks break, and what could rejoin them

## Question

In the Task 0.3 animation, tracks that look like one packet are split (monogenic 9 → 11 over the
Atlantic on Apr 13; zonal 4 → 8 across the dateline on Apr 14). What breaks them, what would
rejoining them change, and can the connectivity WAPER's identification already computes tell a
real continuation from a weld?

Exploration on the development window (2011-04-12T00 … 04-18T23) only. No bar is tested and no
default is changed. The tracks are those of the Task 0.2 log (rung R5, `plan_h5_f14`: persistence
h = 5 m/s, floor = 14 m/s, T21, 24 h running mean, the greedy linker with a ±8° lon, ±6° lat box).

## Setup

- **Relocation.** Track B's last marker is at position b at hour t − 1, and track C's first
  marker is at position c at hour t. The pair counts as a relocation when b and c lie in one
  connected region of {E(t) ≥ E(t, c) − h}, rows poleward of 75°N excluded, longitude periodic.
  In words: at hour t the old position sits on a bump that is less than h below the new marker
  and is joined to it without dropping more than h, so by the persistence rule the two are one
  packet. Each track takes at most one partner, nearest first. The **saddle** is the highest
  level at which b and c are still connected (bisection on the same test).
- **Rejoining.** Relocation pairs are given one identity, then the Task 0.2 statistics are
  recomputed (speed = least-squares slope of unwrapped longitude for tracks ≥ 24 h).
- **Smoothing ladder.** Markers and tracks rebuilt with the envelope truncated at T21, T15 and
  T10 (24 h running mean kept, same h and floor), each with its own relocations.
- **Phase-locking diagnostics**, over tracks ≥ 24 h: (i) the number of sign changes of v at the
  marker per 100 h; (ii) |v| at the marker divided by the largest |v| within ±15° of longitude
  on the same latitude row, median over all track hours. A marker that rides one ridge or trough
  keeps the sign of v and sits near its |v| maximum. A marker that moves with the energy crosses
  from one v feature to the next about 2(c_g − c_p)/λ times per hour, which is about 2 per 100 h
  if c_g − c_p = 10–15 m/s and λ ≈ 3700 km (wavenumber 7 at 50°N). Those two values are assumed,
  not measured.
- **Identification connectivity.** WAPER identification (`_identify_rwps`) on raw hourly v at
  the relocation hour and at ±1 h, at the two operating points in use: package default
  (edge pruning 3e-5, which keeps every edge that passes the geometry tests) and
  `datasets/configs/visualize_operating_point.yaml` (0.02, penalty 4000 km). Both with
  node pruning 20 m/s, 20–80°N. The **carrier** of a marker position is the nearest node of the
  pruned association graph, if it lies within 1000 km. The test value is the number of pruned
  graph edges on the shortest path between the two carriers. One edge joins a ridge and a trough
  that share a stretch of the v = 0 contour. **Null:** the same count for every pair of distinct
  markers (different tracks) at the same hours.
- Command: `python scripts/probe_marker_relocations.py datasets/forecast_bust_hourly.nc
  datasets/figures/2026-12-12-envelope-marker-probe/tracks.csv
  datasets/figures/2026-12-13-marker-relocations` (about 6 min).

## Artifacts

- `scripts/probe_marker_relocations.py`
- `datasets/figures/2026-12-13-marker-relocations/`: `relocations.csv`, `rejoin.csv`,
  `smoothing.csv`, `graph.csv`, `graph_null.csv`, `stdout.txt`
- Animation that prompted this: `datasets/figures/2026-12-12-marker-track-animation/`
  (`scripts/anim_marker_tracks.py`; see the Task 0.3 section of the 2026-12-12 probe log)

## Findings

**The splits are relocations: the highest point of one high-E region jumps to another bump of
the same region.** At T21, 6 of 26 monogenic and 8 of 18 zonal track ends are relocations. The
two bumps differ by 0.1–0.7 m/s and the saddle between them is 0–4.4 m/s below the lower one, well
inside h = 5 m/s. Hops are 420–2560 km in one hour; 6 of 14 change latitude by 11–19°.
(Measurement; that both ends count as one packet is the persistence rule, i.e. true by
construction.)

| pair | hour | hop | Δlat, Δlon | saddle below new peak | graph edges between carriers (default, −1/0/+1 h) |
|---|---|---|---|---|---|
| mono 9 → 11 (Atlantic) | Apr 13 19Z | 1520 km | +8°, +20° | 1.4 m/s | 1 / 1 / 1, same identified path |
| zonal 4 → 8 (dateline) | Apr 14 11Z | 1110 km | −3°, +20° | 0.5 m/s | 1 / 1 / 1, same identified path |
| zonal 9 → 15 | Apr 16 16Z | 1730 km | +5°, +25° | 0.4 m/s | 1 / 1 / 1 |
| mono 13 → 18 | Apr 15 20Z | 2150 km | +19°, −5° | 2.2 m/s | 1 / 1 / 1 |
| mono 18 → 29 | Apr 18 14Z | 2490 km | −14°, −34° | 4.2 m/s | 2 / unconnected / 4 |
| zonal 17 → 21 | Apr 18 19Z | 2560 km | +7°, −51° | 4.5 m/s | 1 / 1 / 1 |
| mono 5 → 9, zonal 2 → 5, 0 → 19, 14 → 20 | | 1460–1980 km | 11–14° | 1.3–3.6 m/s | no node within 1000 km at one end |

All 14 rows: `relocations.csv` and `graph.csv`.

**1. Rejoining on persistence alone fixes fragments but not speeds, and would weld across
latitude.** (Measurement.)

| field | tracks ≥ 24 h | ≥ 48 h | longest | median speed | eastward |
|---|---|---|---|---|---|
| monogenic, as is → rejoined | 13 → 11 | 5 → 6 | 168 h → 168 h | 5.6 → 5.3 m/s | 85% → 82% |
| zonal, as is → rejoined | 12 → 9 | 5 → 6 | 151 h → 168 h | 7.3 → 7.5 m/s | 83% → 89% |

Rejoining rebuilds the 2026-11-14 single Atlantic marker (monogenic 5 → 9 → 11, 308°E → 0°E)
that Task 0.2 could not reproduce, and carries zonal track 0 to 168 h (0 → 19). Median speeds do
not move. Of the 14 hops, 6 are meridional (|Δlat| ≥ 10°); a rule that joins every relocation
would make one identity of two bumps 13–19° of latitude apart whenever the saddle between them
is within h. Persistence has never been tested across waveguides: the plan calibrates h on S13,
two packets on one waveguide.

**2. At T21 the markers ride individual ridges and troughs (conjecture, supported by two
diagnostics).**

| field, truncation | markers / step | relocations (of track ends) | of them |Δlat| ≥ 10° | median speed, rejoined | v sign flips / 100 h | \|v\| at marker ÷ local max |
|---|---|---|---|---|---|---|
| monogenic T21 | 5 | 6 of 26 | 3 | 5.6, 5.3 m/s | 0.4 | 0.84 |
| monogenic T15 | 5 | 3 of 18 | 1 | 6.6, 9.0 m/s | 1.8 | 0.66 |
| monogenic T10 | 3 | 3 of 9 | 0 | 5.1, 8.1 m/s | 1.5 | 0.64 |
| zonal T21 | 4 | 8 of 18 | 3 | 7.3, 7.5 m/s | 1.5 | 0.64 |
| zonal T15 | 4 | 4 of 9 | 0 | 8.9, 10.5 m/s | 1.9 | 0.53 |
| zonal T10 | 3 | 4 of 10 | 0 | 11.0, 11.0 m/s | 1.5 | 0.49 |

The picture: at T21 the envelope keeps a bump on each strong v extremum. The marker rides one
of them, near phase speed, and jumps when another bump in the same region grows taller. The null
it departs from: an envelope with no phase structure has one maximum per packet that moves
continuously at the group speed, so there would be no relocations and v at the marker would flip
about 2 times per 100 h. At T21 the monogenic marker flips 0.4 times per 100 h and sits where |v|
is 84% of its local maximum. At T15 it flips 1.8 times per 100 h. Smoothing more halves the
monogenic relocations, removes most of the meridional ones (6 → 1 at T15, 0 at T10, both
fields) and, once rejoined, raises median speeds by about 3 m/s. At T15 and T10, 3–4
relocations per field remain (median hops 1600–3000 km), and median speeds stay at 5–11 m/s. What stays unexplained: whether the slow speeds are phase-locking or slow packets in
this week. This one week cannot separate the two; synthetic S01 with S10 asymmetry can.

**3. Identification's within-timestep connectivity separates along-waveguide hops from the
rest (fit on 14 cases).**

- 7 of 14 relocations have carriers at most one edge apart (default operating point), against
  8% of pairs of distinct markers at the same hours (7% at the visualize operating point).
- By direction: 6 of the 8 relocations with |Δlat| < 10° are one edge apart (7 of 8 at the
  visualize point), against 1 of the 6 with |Δlat| ≥ 10°.
- The count is stable: identical at −1, 0 and +1 h for 12 of 14 pairs. This test does not use
  identified paths, which flip between 2 and 13 nodes from hour to hour (register).
- Limits:
  - "Connected at all" carries no information at the default operating point: 93% of
    distinct-marker pairs are connected, which is the path welding of the legacy method. Only
    the short distance (≤ 1 edge) discriminates.
  - One edge can be long. Zonal 17 → 21 is a 51° upstream hop that is one edge apart.
  - 6 of 14 relocations have no node within 1000 km at one end. Node pruning at 20 m/s drops
    weak extrema, and nearest-node attachment within 1000 km is a stand-in for the plan's C4
    attachment by basin.

**4. The planned C3 gate makes identity depend on the time step (arithmetic).** The gate
60 m/s · Δt + 500 km is 716 km at Δt = 1 h and 1796 km at Δt = 6 h. 1 of the 14 hops fits the
hourly gate and 9 of 14 fit the 6-hourly one. The same field would give different identities
hourly and 6-hourly. Metamorphic property M2 (temporal subsampling) would flag this on real data.

## Decisions

None. The proposals are drafted for Joy in
`superpowers/plans/design/2026-12-13-amendment-draft-relocations.md`; the plan is unchanged.

Considered and not pursued: taking the E-weighted centroid of a marker's basin as the track
position. It would smooth the hops but not remove them: a neighbouring lobe that joins the basin
at a saddle enters with its full weight. In addition, the centroid of a crescent-shaped basin can
fall outside it, and C2 basins reach down to the 14 m/s floor, so the position would depend on
the floor.

## Next

Joy: the draft amendment (relocation events in C3, the graph-adjacency qualifier, moving the
smoothing calibration up to Phase 2 with a phase-lock metric, two scenario changes). Joy's
verdict on the Task 0.3 figures and animation still goes into `assessments/`.
