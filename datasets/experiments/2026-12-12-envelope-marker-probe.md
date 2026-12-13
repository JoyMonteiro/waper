# 2026-12-12 — envelope-marker probe, logged (tracking reset Task 0.2)

## Question

Do the two 2026-11-14 conclusions survive when the probe is done properly (1° block mean,
T21, the 75° cut, great-circle distances)?

1. Marker tracks of a smoothed amplitude field do not weld, and move at group-velocity speeds.
2. The monogenic envelope removes the axis-tilt bias of the zonal Hilbert envelope without
   costing marker stability.

Source numbers: `tracking_reset_plan.md` §3.4 and §3.6, copied into
[`assessments/2026-11-14.md`](../../assessments/2026-11-14.md). This is a probe on development
data, not Gate G0.

## Setup

- Data: `datasets/forecast_bust_hourly.nc`, 2011-04-12T00 … 2011-04-18T23, 168 hourly steps,
  NH only. Nothing outside that window is read (the 24 h running mean uses `mode="nearest"`
  at the window edges).
- Input: 4 × 4 block mean (`waper.io.fields.load_v`, centres 89.625 … 0.625), then linear
  interpolation by the 0.375° offset onto the whole-degree SHTns grid (regular with poles,
  181 × 360), NH reflected evenly across the equator.
- Amplitude fields: `monogenic` (total wavenumber n = 4–24, truncation 42) and `zonal`
  (zonal wavenumber 3–11). Smoothing: T21 then 24 h running mean.
- Markers: 0-dimensional persistence of superlevel sets, periodic longitude, rows 20–75°N,
  and (final rung only) a marker must be a 3 × 3 local maximum of the uncut field.
  Linking: the 2026-11-14 greedy nearest-neighbour linker (box ±8° lon, ±6° lat, no coasting).
- Threshold settings, fixed before running: `abs_h4_f12` (h = 4, floor = 12 m/s) and
  `abs_h6_f14` (the two 11-14 settings), `plan_h5_f14` (plan §4.3 defaults), `rel_p99`
  (h = 0.12, floor = 0.35 × the field's 99th percentile in 20–75°N, the 11-14 monogenic run).
- Track speed: least-squares slope of unwrapped longitude against time, for tracks lasting
  ≥ 24 h, converted to m/s at the track's mean latitude. "Eastward" = slope > 0.
- Ladder (each rung changes one ingredient): R0 replica of 11-14 (every 4th point, Gaussian
  σ = 5° lat × 10° lon, 20–80°N, 78.6 km per degree of longitude everywhere) → R1 block mean
  → R2 T21 → R3 75° cut → R4 great-circle distance → R5 interior maxima (final).
- Command: `python scripts/probe_envelope_markers.py datasets/forecast_bust_hourly.nc
  datasets/figures/2026-12-12-envelope-marker-probe` (3.7 min).

## Artifacts

- `scripts/probe_envelope_markers.py` — supersedes `diag_envelope_marker_probe.py`,
  `diag_tilt_probe.py` and `diag_monogenic_marker_probe.py` (kept: the plan cites them)
- `datasets/figures/2026-12-12-envelope-marker-probe/`: `stdout.txt`, `part_a.csv`,
  `part_b.json`, `part_c_summary.csv` (all rungs × fields × settings), `tracks.csv`
  (R5, one row per track × hour; input to Task 0.3)

## Findings

**Conclusion 2 holds. Conclusion 1 holds for welding, but its speed evidence was a grid
artefact.** The 11-14 headline "median step 79 km/h = 22 m/s" is the length of one 1° grid
cell at 45°N: with 78.6 km per degree of longitude applied everywhere, every one-cell zonal
hop measures exactly 78.6 km, and at 1° and 1 h most markers move zero or one cell per step.
With great-circle distance the median is 50 km (zonal) and 0 km (monogenic). The per-step
median carries no speed information at this resolution. Speeds must come from track slopes.

### A. Synthetic packet on the sphere, true peak 30 m/s

| case | monogenic peak | maxima | zonal peak | maxima |
|---|---|---|---|---|
| axis 0° | 29.7 | 1 | 27.2 | 1 |
| axis 15° | 29.7 | 1 | 26.4 | 1 |
| axis 30° | 29.8 | 1 | 24.1 | 1 |
| axis 45° | 29.8 | 1 | 21.3 | 1 |
| axis 60° | 29.7 | 1 | 19.4 | 1 |
| axis 0°, phase tilt 30° | 29.1 | 1 | 28.6 | 1 |
| axis 0°, phase tilt 50° | 28.3 | 1 | 27.1 | 1 |

Same pattern as 11-14 (which used a plane packet of wavelength 45°). The zonal envelope did
not fragment at 60° here (11-14 plane version: 5 maxima); the maxima count uses persistence
h = 2 m/s, floor = 10 m/s, a different counter from 11-14.

### B. Strong extrema (850 with |v| ≥ 20 m/s, 25–75°N, 6-hourly)

| | monogenic | zonal | 11-14 (mono / zonal) |
|---|---|---|---|
| share with E < \|v\|/2 | **3.4%** | **23.3%** | 7.4% / 27.5% |
| median E / \|v\| | 0.75 | 0.66 | 0.73 / 0.64 (by angle bin) |

### C. Marker tracks, setting `plan_h5_f14`

| rung | field | markers / step (median) | step km median / p95 / max | steps > 300 km/h | longest | tracks ≥ 48 h | eastward | median speed |
|---|---|---|---|---|---|---|---|---|
| R0 replica | monogenic | 3 | 79 / 136 / 261 | 0% | 98 h | 4 | 100% | 6.2 m/s |
| R0 replica | zonal | 3 | 79 / 171 / 865 | 1.4% | 168 h | 4 | 100% | 10.7 m/s |
| R1 block mean | monogenic | 3 | 79 / 136 / 261 | 0% | 98 h | 4 | 100% | 6.2 m/s |
| R1 block mean | zonal | 3 | 79 / 157 / 865 | 1.4% | 168 h | 4 | 100% | 10.7 m/s |
| R2 + T21 | monogenic | 6 | 0 / 136 / 561 | 0.5% | 168 h | 4 | 92% | 6.3 m/s |
| R2 + T21 | zonal | 4 | 79 / 157 / 818 | 1.3% | 151 h | 5 | 83% | 7.3 m/s |
| R3 + 75° cut | monogenic | 6 | 0 / 136 / 550 | 0.2% | 168 h | 6 | 79% | 5.5 m/s |
| R4 + great circle | monogenic | 6 | 0 / 135 / 222 | 0% | 168 h | 6 | 79% | 5.5 m/s |
| R4 + great circle | zonal | 4 | 51 / 142 / 797 | 0.6% | 151 h | 5 | 83% | 7.3 m/s |
| **R5 interior maxima** | **monogenic** | 5 | 0 / 136 / 222 | **0%** | 168 h | 5 | **85%** | 5.6 m/s |
| **R5 interior maxima** | **zonal** | 4 | 51 / 142 / 797 | **0.6%** | 151 h | 5 | **83%** | 7.3 m/s |

R0 reproduces 11-14 (monogenic 79 / 136 / 261 km, 0%, longest 100 h at `rel_p99`; zonal
79 / 157 / 865 km, 1.3%, 168 h). The other three settings move these numbers little: at R5,
eastward share 0.82–0.92, steps > 300 km/h 0% (monogenic) and 0.5–0.6% (zonal) for all four.
Full table: `part_c_summary.csv`.

- **Subsample → block mean (R0 → R1):** no effect after smoothing.
- **Gaussian → T21 (R1 → R2):** the largest change. T21 smooths less in longitude than a
  10° Gaussian, so markers per step rise (3 → 5–6), the share of eastward tracks falls from
  100% to 83–92%, and slow or stationary markers appear.
- **75° cut (R2 → R3)** and **interior maxima (R4 → R5).** The cut alone made things worse
  for the monogenic field: the rows just poleward of 75° carry the spurious polar E, so the
  cut row becomes a line of maxima. Two of the three westward monogenic tracks at R4 sat on
  75°N (72 h at −1.5 m/s; 101 h ending there at −0.1 m/s). Requiring a marker to be a local
  maximum of the uncut field removes them (eastward 79% → 85%). This rule is new; it was
  added on this development window and is part of the configuration taken to G0.
- **Speeds.** Median over tracks ≥ 24 h is 5–7 m/s, but long tracks run faster: monogenic
  168 h at +13.0 m/s (31°E → 129°E), 76 h at +12.9 m/s; zonal 151 h at +10.3 m/s, 96 h at
  +15.5 m/s. Short tracks near stationary features pull the median down.

## Decisions

- Configuration going to G0: R5 (block mean, T21, 24 h, 20–75°N, interior maxima, great-circle
  distances), plan §4.3 thresholds (h = 5, floor = 14 m/s) for both fields. Fixed in
  `scripts/gate_g0.py` and committed before G0 runs.
- The 11-14 statement "79 km/h median is 22 m/s, inside the published group-velocity range"
  (plan §3.4, `assessments/2026-11-14.md`) is not supported: it is the grid spacing. Not edited
  here; flagged for Joy.

## Task 0.3 — the two tracks to inspect (figures for Joy; no verdict here)

Figures: `datasets/figures/2026-12-12-marker-track-figures/` (`hovmoller.png`,
`maps_{monogenic,zonal}.png`, `atlantic_{monogenic,zonal}.png`), from
`python scripts/fig_marker_tracks.py datasets/forecast_bust_hourly.nc
datasets/figures/2026-12-12-envelope-marker-probe/tracks.csv datasets/figures/2026-12-12-marker-track-figures`.
Tracks are R5, `plan_h5_f14`.

**Hourly animation (added 2026-12-12, after review).** The daily polar-stereo maps sit 24 h
apart while markers move about 1° an hour, and the Hovmöller takes the maximum of E over latitude,
so neither shows hops between maxima. `datasets/figures/2026-12-12-marker-track-animation/`
(`index.html` viewer with slider, `tracks.mp4`, `frames/`), from `python
scripts/anim_marker_tracks.py datasets/forecast_bust_hourly.nc
datasets/figures/2026-12-12-envelope-marker-probe/tracks.csv
datasets/figures/2026-12-12-marker-track-animation`: every hour, PlateCarree 15–80°N with the
seam at 263°E, both fields; E shaded, v given the same 24 h running mean as E and contoured at
±10 m/s, markers; tracks lasting ≥ 24 h keep their whole path (dashed, with an x at the end, once
they end) and shorter ones a 24 h tail; and a latitude–time strip of every track lasting ≥ 24 h.

What the figures show, stated as observations; whether each is
one packet is Joy's call and goes into `assessments/`.

- **The long Eurasian track.** Monogenic track 4: 168 h, 31°E 43°N (Apr 12) → 129°E 35°N
  (Apr 18), +13.0 m/s, latitude range 35–63°N. Zonal track 0: 151 h, 39°E → 111°E, +10.3 m/s,
  ends Apr 18 06Z. On the daily maps both follow one region of high E that moves from the
  Black Sea across Siberia to China. Points to check: (a) on Apr 14–15 that region stretches
  north–south over western Siberia and the marker moves from its southern to its eastern part;
  (b) the zonal track makes a short excursion to about 63°N near 100°E on Apr 17–18 and comes
  back, the kind of hop between two maxima that the step statistics cannot see; (c) in the
  Hovmöller the track's slope is close to that of the v phase lines it sits on, so whether it
  moves at group or phase speed is not settled by eye.
- **The Atlantic marker.** The 11-14 single marker (303°E → 355°E, ending Apr 14 ~15Z) is
  not reproduced: at R5 the monogenic field gives track 9 (311–316°E, Apr 12 13Z – 13 18Z),
  then track 11 (336°E → 0°E, Apr 13 19Z – 15 01Z), and from Apr 14 12Z a new track 13 west of
  it (313°E 48°N → 323°E 35°N, Apr 14 07Z – 15 19Z). On the 6-hourly maps, 9 and 11 lie in
  one elongated region of high E whose maximum moves about 20° downstream in a few hours; the
  ±8° linker gate breaks the track there. Track 11 ends over Europe on Apr 15 ~01Z while E there
  stays elevated. The zonal field shows the same sequence: track 5 (298°E → 320°E, Apr 12–13), then 7
  (342°E → 357°E, Apr 13–14), then 9 appearing to the west (297°E → 308°E, Apr 14–16).

## Next

Joy's reading of the Task 0.3 figures (into `assessments/`); Task 0.4 (data audit); Gate G0.
