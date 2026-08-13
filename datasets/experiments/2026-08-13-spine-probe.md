# 2026-08-13 — §0.2 spine probe (graph-native group tracking)

## Question

Before any module code: does the RWP-level tracking spine hold over the purple window
(A6), does it over-connect instead of breaking (A7), how bad is membership churn (A2),
and what `n` — per species — does the amplitude fit actually see (A3/R1)?

The node-spacing distribution is read for **two** gates: §3.3's degrees of freedom and
§0.1's decidability verdict (F1). Cross-link: [`assessments/2026-08-13.md`](../../assessments/2026-08-13.md)
(§0.1 pre-registration). Verdict itself is Task 4's, not this entry's.

## Setup

- Dataset: `datasets/forecast_bust_hourly.nc`, `2011-04-12 … 2011-04-18`, 168 hourly steps,
  coarsened 4× (lat/lon), `longitude % 360` then sorted. Grid spacing after coarsening: **1.0°**.
- Operating point (= `scripts/diag_purple.py:25-38`): `clip_value=2, extrema_threshold=10,
  min_latitude=20, max_latitude=80, node_pruning_threshold=20, edge_pruning_threshold=0.02,
  max_edge_weight=1, track_pruning_threshold=8000`.
- Features: `extract_features(..., 10, thr, footprint_fraction=3)` with `thr` = 90th pct of |v|;
  `track_features(fb)` at defaults.
- Command: `python scripts/diag_spine_probe.py`
- dt = 1 h.

## Artifacts

- `scripts/diag_spine_probe.py` (throwaway; not imported by the package, no unit tests)
- `/tmp/spine_probe.csv` — 271 rows (spine-track × timestep), 10 spine tracks
- `/tmp/spine_probe_state.pkl` — cached `(Waper, feature_tracks, lon_grid_deg)`

## Findings

### Node counts — the R1 degrees-of-freedom gate

| n_nodes | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steps | 86 | 38 | 27 | 25 | 29 | 20 | 25 | 9 | 5 | 5 | 1 | 1 |

mean 4.59, median 4.0, IQR [2, 6], min 2, max 13.

Per-species minimum `min(n_max, n_min)`: 1 → 124 steps, 2 → 52, 3 → 49, 4 → 34, 5 → 10, 6 → 2.

- **Fraction of steps eligible for the 4-parameter branch** (`n ≥ 5` and both species ≥ 2):
  **44.28%** (120/271).
- **32% of steps sit at the 2-node identification floor** (`rwp_graph.py:544`) — the
  "4–8 nodes per packet" premise is not what the data does.
- Of the 120 eligible steps, **15.83%** returned `a ≥ 0` (upward curvature → no vertex).
  Total steps with no prototype vertex: **62.73%**.

### Node spacing and packet width — the F1 decidability gate

| quantity | min | p25 | median | p75 | max | mean | sd |
|---|---|---|---|---|---|---|---|
| `spacing_deg_median` (Δs) | 6.02 | 16.04 | **24.07** | 34.09 | 74.21 | 25.69 | 12.35 |
| `width_deg` | 6.02 | 27.58 | **79.22** | 159.44 | 369.03 | 103.92 | 88.76 |

Predicted `c_g − c_p = 2βk²/(k²+l²)²`, `k = π/Δs`, at 45°N:

| Δs | λ | zonal wavenumber | l = 0 | l = k/2 | l = k |
|---|---|---|---|---|---|
| 16.04° (p25) | 32.1° | 11.2 | 0.239 °/hr | 0.153 | 0.060 |
| 24.07° (median) | 48.1° | 7.5 | **0.538 °/hr** | 0.344 | 0.135 |
| 34.09° (p75) | 68.2° | 5.3 | 1.080 °/hr | 0.691 | 0.270 |

Measured Δs is **far sparser** than the 5.7–12° the stated packet geometry implies, and
`width_deg` runs to 369° — i.e. paths wrap most of a latitude circle. Both point the same
way as the over-connection numbers below: the wide spacing is partly real sparsity and
partly welded paths, and Task 4 must not read the median Δs as clean packet geometry.

### Membership churn and lineage coverage

- `jaccard_prev` (n = 255): mean 0.773, p25 0.545, median 0.875, p75 1.000, min 0.083.
  **Fraction of steps with Jaccard < 0.2: 1.48%.**
- `coverage` (lineage-attached fraction of path nodes): mean **0.974**, median 1.000,
  min 0.500. **Fraction of steps with coverage < 1: 8.49%.**

Churn is mild and coverage is high — the R2 concern (Jaccard collapse being a coverage
artifact) does **not** bite on this window.

### Over-connection

| quantity | p25 | median | p75 | max |
|---|---|---|---|---|
| `fp_area` (stereo m²) | 8.36e12 | 1.23e13 | 1.61e13 | 4.56e13 |
| `fp_jump_km` | 45.4 | 129.4 | 1209.2 | 5757.0 |

**A quarter of all steps jump the footprint centroid by > 1200 km in one hour**, and the
max is 5757 km/hr. That is not packet motion.

### Spine tracks

| track_id | n_steps | t0 | t1 | lon0 | lon1 |
|---|---|---|---|---|---|
| 0 | **168** | 0 | 167 | 141.4 | −36.9 |
| 1 | 26 | 139 | 164 | −168.1 | −150.0 |
| 2 | 25 | 143 | 167 | 108.6 | 129.3 |
| 3 | 12 | 156 | 167 | 25.1 | 21.3 |
| 4 | 10 | 156 | 165 | −166.7 | −123.1 |

**Track 0 spans the entire 168-hour window** — every timestep, one track. Its own numbers:
`width_deg` median 143.9, max 369.0; `n_nodes` median 6, max 13; `fp_jump_km` median 222.8,
p95 3751.7, max 5757.0; `jaccard_prev` mean 0.759, min 0.083.

This is the A7 failure mode, measured: the spine does not break, it **welds**. A track that
never terminates over a 7-day window, whose footprint centroid teleports several thousand km
within an hour and whose path spans 369° of longitude, is not one packet's lifecycle.

### Prototype center series (feeds Task 4's decidability test)

Longest track (id 0), `s_peak_km` where defined, converted to degrees at 78.6 km/°, plain OLS
against time:

```
n = 99   slope = -0.2294 °/hr   stderr = 0.1067 °/hr      (2·stderr = 0.2134 °/hr)
```

Step-to-step |Δcenter| on that series (n = 98): median **5.86°**, p95 **125.56°**, max **326.50°**.

**Read this slope as an instrument reading, not as c_g.** It is (i) an arc-length coordinate
along a path whose length and endpoints change every step, (ii) computed on the welded track 0,
and (iii) *negative* — westward. The stderr is the number Task 4 needs; the slope itself is
not a c_g estimate and must not be quoted as one.

`d_asym` (n = 120): mean 0.042, sd 0.247, p25 −0.105, median 0.048, p75 0.204, range
[−0.544, 0.598] — small and roughly symmetric about zero, i.e. no large systematic crest/trough
energy offset at this operating point.

## Decisions

- Δs, width, eligibility, coverage, Jaccard, and the 0.1067 °/hr stderr above are the inputs
  Task 4 substitutes into §0.1's closure. **No verdict is rendered here** (pre-registration).
- The continuity bar cannot be calibrated from track 0's `s_peak_km` series as-is (p95 = 125.6°
  against a provisional 3°); the series is dominated by path-geometry churn on a welded track.
  Task 4 must decide the bar knowing that, and flag it.
- No package code was changed to make the probe run (only Task 2's `TrackStep.cluster_id`,
  which the probe consumes). One deviation from the plan's listing: `float(Series).mean()` in
  the `frac_fittable` line raises; parenthesised to `float(Series.mean())`. Caching is wrapped
  in try/except so an unpicklable state degrades to an uncached run.

## Next

1. **Task 4** — substitute median Δs = 24.07°, render the decidability verdict against
   2·stderr = 0.2134 °/hr, name which of the four mutually-inconsistent premises survives
   (measured width 79° median / 369° max and node count median 4 falsify the 40–60°/4–8
   premise outright), and freeze A §5's four bars. **Joy signs off.**
2. Carry the over-connection numbers into A §5's criterion-3 evaluation. On this evidence the
   spine gate (Task 10) is at real risk, and that is exactly what the probe was for.
