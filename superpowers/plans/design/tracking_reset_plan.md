# Tracking Reset — Critical Assessment and Implementation Plan

> **Status:** proposed and approved 2026-11-14 (§9 records the decisions); amplitude-field
> choices amended 2026-12-12 (§3.6, §4.2, §4.3).
> **Audience:** Joy (decisions in §9) and the implementing model (everything else). Written to
> be executed cold: every claim about the code cites a file, every number cites its log.
> **Supersedes, if approved:** `graph_native_group_tracking_plan.md` (Design A),
> `union_graph_group_tracking_plan.md` (Design B) and
> `implementation/2026-08-13-graph-native-group-tracking.md`. It revives the architecture of
> `envelope_track_hybrid_plan.md` in a changed form (§3.3 says what changed and why).

---

## 1. Summary

Tracking has been stuck since June for one reason that the design documents kept circling
without naming: **WAPER tracks objects whose per-timestep definition is not stable in time, and
there is no test bed that can show a tracker is wrong in less than a week.** Both need fixing,
and the second one first.

The recommendation, in three sentences:

1. **Identity comes from tracked maxima of a smoothed packet-amplitude field** (an
   orientation-free envelope of `v`, §3.6; the zonal Hilbert envelope that already exists in
   `scripts/method_comparison/masks.py` is kept as a comparison). The envelope
   is used only to say *where a packet's centre is and which packet a location belongs to*. It
   is never thresholded to define extent, so the do-not-retry register is respected.
2. **Anatomy comes from the graph.** Crests, troughs, edges and feature lineages are attached
   to packets by location. Phase speed, group speed, trough handoffs and the tilt-robust
   footprint all stay graph-derived. This is where WAPER's scientific differentiation lives and
   none of it is discarded.
3. **A tracker-agnostic benchmark is built before the tracker**: a synthetic scenario suite
   with exact truth, metamorphic tests that need no truth, and a small annotated real-data set.
   The existing tracker is scored on it first, so progress is measured rather than argued.

The flowline (Zimin 2006 streamline) Hilbert transform is **not** recommended now. §3.5 gives
the reasoning and the measurable condition that would change that answer; §3.6 gives the cheaper
answer to the tilt problem that the flowline transform exists to solve.

---

## 2. Critical assessment — why tracking has not converged

### 2.1 What the record shows

| Layer | State | Evidence |
|---|---|---|
| Extrema, clustering, association graph | Sound. Precise against the envelope (WAPER-only area 0.04; detection agreement 1.0 for GT ≤ 0.04). | `results/method_comparison_sweep.csv`, `assessments/2026-08-07.md` |
| Feature (crest/trough) lineages | Sound. IoU 0.84–0.94 with the match until the feature physically decays. | `scripts/diag_purple.py`, `handoff_feature_tracks.md` |
| RWP path selection (`get_ranked_paths`) | **Unstable in time.** On hourly data the same region flips between a 2-node pair and a 13-node chain; path width runs from 6° to 369°. | `datasets/experiments/2026-08-13-spine-probe.md` (node-count and width tables) |
| RWP-level tracking graph | **Welds.** One track spans all 168 h; 26.2% of steps move the footprint centroid more than 1000 km in one hour (max 5757 km). | same log, "Over-connection" |
| Group-velocity estimate (Design A) | **Not executable.** With welded steps removed the median packet has 2 nodes, and 7.7% of steps can support the 4-parameter fit. | same log, "de-welded cut" |

### 2.2 Three stacked causes

**Cause 1 — tracking-by-detection on an unstable detector.** `get_ranked_paths`
(`waper/identification/rwp_graph.py:424`) enumerates simple paths, ranks them by summed edge
weight and accepts them greedily under a global exclusivity rule. That is a combinatorial
selection, so it is *discontinuous* in its input: a 1 m/s change in one extremum can move a
node across `node_pruning_threshold`, remove an edge, and hand the top rank to a completely
different path. Each timestep is solved independently, so nothing ties the answer at *t* to
the answer at *t−1*. Any tracker that links those objects inherits the flips. This is the root
cause; causes 2 and 3 are how it shows up.

**Cause 2 — the link criterion has no scale.** `build_tracking_graph`
(`waper/tracking/tracking_graph.py:13`) adds an edge for any non-zero energy overlap. The
distance gate is 8000 km, which is about 101° of longitude per hourly step, so it never
fires. `get_track_paths` then maximises *summed* edge weight, which rewards the longest chain.
A hemisphere-wide path at one timestep overlaps everything at the next, so one long path is
enough to weld two lifecycles permanently.

**Cause 3 — the objects are made of phase features, identity moves at group velocity.**
Established on 2026-06-19 and correctly registered as do-not-retry. Designs A and B were
attempts to recover group-velocity identity from phase objects. A's spine failed its probe
(cause 2); B needs an anti-welding mechanism that was never designed.

### 2.3 Three process problems

These matter as much as the algorithmic ones, because they are why four months produced
about 3,700 lines of design and review and no merged tracking code.

- **One case carried every decision.** April 2011 was the tuning set, the acceptance test and
  the gate between designs. The target itself ("purple reaches ~40°E by Apr 17") was a goal
  written into a handoff file, not a measurement; `assessments/2026-08-13.md` §0 already
  flags it as hearsay at two removes.
- **No design could fail cheaply.** The §0.2 probe was the right instinct and it worked: it
  killed Design A in an afternoon. But it was hand-built for one question. There is no standing
  harness where a new idea meets twenty adversarial cases in ten minutes.
- **"Robust" was never defined operationally.** Nothing states what a tracker must be
  invariant to. So welding was discovered by reading a table, not by a failing test.

What worked and should be kept: pre-registration, probe-before-module ordering, the
assessment log and the do-not-retry register. This plan uses all four.

### 2.4 What "robust" will mean from here on

A tracker is robust if its output is stable under changes that do not change the physics. Stated
as testable properties (§5.3 turns each into a test):

1. a small perturbation of the field (1 m/s noise) does not change track identities;
2. sampling the same atmosphere at 1 h, 3 h or 6 h gives the same tracks;
3. coarsening 0.25° → 1° → 2.5° gives the same tracks;
4. rotating the field in longitude rotates the tracks and changes nothing else;
5. running time backwards gives the same tracks with genesis and lysis swapped;
6. tracking a sub-window reproduces the full-run tracks inside that window;
7. an individual crest crossing an identification threshold does not end or fork a packet.

The current tracker demonstrably fails 1, 2 and 7. No property here needs ground truth.

---

## 3. Approaches considered

### 3.1 Option 1 — repair the footprint-overlap spine (not recommended)

Tighten the distance gate, turn on `track_weight_threshold`, replace summed-weight path
extraction, segment welded tracks at centroid jumps (the "Task 3b triage" proposed on
2026-08-13). Cheap, and it would remove the worst welds. It does not touch cause 1: the objects
being linked still flip between 2 and 13 nodes, so every gate becomes a threshold trading welds
for fragments. This is the tuning treadmill the register exists to stop. **Rejected as the main
line.** The legacy tracker is kept unchanged as the benchmark baseline.

### 3.2 Option 2 — fully graph-native space-time segmentation (Design B, completed)

Lineages as nodes, association-graph edges accumulated over time, packets as components cut at
amplitude valleys on the lineage × time lattice. Elegant and envelope-free. But identity then
depends on a chain of four fragile stages (clustering → association edges → lineage matching →
graph cut), each with its own thresholds, and the anti-welding cut needs a smoothed amplitude
on graph nodes, which is an envelope by another name, computed on an irregular lattice with
far worse tooling. **Deferred**, not rejected: the benchmark of §5 is tracker-agnostic, so B can
be built later and scored against the same suite if anyone wants a second opinion.

### 3.3 Option 3 — envelope markers for identity, graph for anatomy (recommended)

Track persistent maxima of a smoothed packet-amplitude field; attach graph structure by
location. This is the family every published RWP tracker belongs to (Souders et al. 2014 track
envelope maxima after T21 + 24 h smoothing and report POD ≈ 93%, FAR ≈ 20%), and it is the
architecture of `envelope_track_hybrid_plan.md`, which was committed on 2026-08-13 and then set
aside. Three things differ from that draft:

| Hybrid draft (Aug 13) | This plan | Why |
|---|---|---|
| Threshold the envelope, label connected regions, track region footprints by IoU | Track **points**: persistence-filtered maxima. Regions are watershed basins used only as labels | Thresholded regions weld exactly like RWP polygons do. Maxima do not: two packets on one waveguide are two maxima however shallow the valley above the threshold. Also stays inside the register row on 2-D envelope thresholding |
| Envelope fixed as Zimin zonal | Amplitude field behind an interface; Zimin zonal default, alternatives scored on the benchmark | Removes the "parity pressure" worry: the choice becomes an empirical row in a scorecard, not a commitment |
| Acceptance = the purple goal | Acceptance = benchmark bars frozen before the tracker runs | §2.3 |

**Joy's 2026-08-13 objection, answered directly.** The objection was that an envelope spine
(i) creates pressure to reproduce the streamline transform, and (ii) is weakest in the
nonlinear, amplitude-varying cases where the graph is strongest. On (i): parity only matters if
the envelope's *values or extent* are a product. Here they are not; only the location of its
smoothed maxima is used, and that is insensitive to second-order envelope fidelity. On (ii): this
was testable, so it was tested, on the case Ghinassi et al. (2018) single out as adversarial.

### 3.4 Evidence: a read-only probe on April 2011 (2026-11-14)

`scripts/diag_envelope_marker_probe.py` (throwaway, not lint-clean, not yet logged in
`datasets/experiments/`). Same data and window as the spine probe: `forecast_bust_hourly.nc`,
Apr 12–18, hourly, 1° (subsampled 4×, not area-averaged), 20–80°N. Envelope → Gaussian smoothing
(σ = 10° lon, 5° lat, standing in for T21) → 24 h running mean → persistence-filtered maxima →
gated nearest-neighbour linking.

| Quantity | Legacy spine (Aug 13 log) | Zimin-zonal markers | Peak-hold markers |
|---|---|---|---|
| Objects per timestep | paths of 2–13 nodes | 2–4 markers (median 3) | 1–3 (median 2–3) |
| Per-step displacement, median | 129 km | 79 km | 79 km |
| Per-step displacement, p95 | > 1209 km (p75) | 157–191 km | 193–236 km |
| Per-step displacement, max | 5757 km | 561–917 km | 712 km |
| Fraction of steps > 300 km/h | (26.2% > 1000 km/h) | 1.3% | 2.6–3.0% |
| Track speeds (LS slope) | −0.23 °/hr on welded track | +0.3 to +1.0 °/hr, all eastward | +0.1 to +1.4 °/hr |
| Tracks ≥ 48 h | 1 welded 168 h track | 4–5 | 4 |

Two persistence settings were run (h = 4, floor = 12 m/s and h = 6, floor = 14 m/s); the rows
give the range. Reading it honestly:

- **The welding is gone and the motion is physical.** 79 km/h median is 22 m/s, inside the
  published group-velocity range. This is the single most important number in this document.
- **The zonal Hilbert envelope is the better marker field on its supposedly worst case.** The
  transform-free "peak-hold" alternative (moving maximum of |v|) is noisier and latches onto
  strong quasi-stationary features (one track wanders 68°N → 35°N at +0.14 °/hr).
- **The Atlantic packet:** a marker starts at 303°E on Apr 12 00Z and moves to about 355°E by
  Apr 14 ~15Z at +1.0 °/hr, then ends. Whether it decays there or is absorbed into a
  neighbouring basin was not inspected. This does **not** reproduce the purple goal and no claim
  is made that it should (§9, decision 2).
- **Not yet shown:** one Zimin track spans all 168 h (42°E → 129°E at +0.60 °/hr). Its per-step
  motion is smooth, but a marker that hops between adjacent packets slowly would look the same in
  these statistics. It needs eyes. Also the thresholds were chosen a priori but only two settings
  were tried, smoothing was Gaussian not T21, and seven days is seven days.

The probe justifies building Option 3. It does not validate it; Gate G0 (§7) repeats it with
pre-registered bars on data the probe has not touched.

### 3.5 The flowline Hilbert transform — assessment

What it buys: a more faithful envelope where the waveguide departs strongly from a latitude
circle (blocking, deep meanders, cut-offs).

What it costs: (a) **data that is not on disk** — every file in `datasets/` holds only `v`; the
streamline transform needs `u` as well; (b) a definition of "background flow" (a time filter and
its cutoff: a new tunable with no obvious default); (c) streamline integration, two
interpolations per timestep, and seam handling at the pole and where streamlines close; (d)
realistically one to two weeks plus a multi-GB download, before any tracking question is
answered.

Why it is not needed now: the defect it repairs (a packet whose axis is not zonal, §3.6) can be
repaired without `u`, without streamlines and without a background-flow definition, by an
orientation-free envelope computed from `v` alone. That is cheaper and was tested on the same
day; the streamline transform stays in reserve behind it.

**Pre-registered trigger for revisiting.** Build it only if both hold, *with the
orientation-free envelope of §3.6 already in use*: (1) synthetic scenario
S23 (meandering waveguide, §5.2) shows marker-track fragmentation or centre error at least
twice that of its straight-waveguide twin S01; and (2) on real data, at least 20% of annotated
track breaks (§5.4) sit where the annotated packet path departs more than 15° of latitude from a
latitude circle. If only (1) holds, try the cheaper fix first: compute the envelope along the
graph-derived waveguide latitude instead of along latitude circles.

### 3.6 Meridional tilt, and the orientation-free envelope (added 2026-11-14)

Joy's objection, raised on reading the first draft: *a zonal Hilbert transform will mis-capture
meridional tilt.* It was tested the same day. The objection is correct, in one specific sense,
and it changes the default amplitude field.

**Two different things are called "tilt".**

- *Phase tilt*: the troughs lean (SW–NE or NW–SE) but the packet's axis runs along a latitude
  circle. A zonal transform is **exact** here: along any latitude it still sees a carrier of
  zonal wavenumber k under a slowly varying amplitude.
- *Axis tilt*: the packet itself runs across latitude circles (a meandering or split jet, a
  packet moving from the subtropical to the polar waveguide). Now every latitude circle cuts
  the packet obliquely: it sees a stretched wavelength (k·cos α, which leaves the 3–11 band as α
  grows) and a wave train truncated to less than a wavelength. The envelope comes out too low
  and broken into pieces. This is the "fractures tilted packets across rigid latitude bands"
  failure already in the do-not-retry register.

**Measured** (`scripts/diag_tilt_probe.py`, synthetic packet, wavelength 45°, true peak 30 m/s):

| Case | Zonal Hilbert: peak | maxima | Orientation-free: peak | maxima |
|---|---|---|---|---|
| axis 0°, phase tilt 30° / 50° | 30.0 / 29.1 | 1 | 29.9 | 1 |
| axis tilt 15° | 28.6 | 1 | 29.9 | 1 |
| axis tilt 30° | 24.5 | 1 | 29.9 | 1 |
| axis tilt 45° | 20.7 | 1 | 29.9 | 1 |
| axis tilt 60° | 19.1 | **5** | 29.8 | 1 |

(Orientation-free peaks are with a total-wavenumber band of 2–20. With the band set to 3–11, as
one would naively copy from the zonal filter, the orientation-free peak is a uniform 22: a
band-width artefact, not an orientation effect. The band must be wide.)

On real data (April 12–18 2011, 916 extrema with |v| ≥ 20 m/s, 25–75°N), the share of strong
extrema where the envelope is **less than half** of |v| at the extremum is **27.5% for the zonal
envelope and 7.4% for the orientation-free one**. The zonal ratio also falls with the local
wavevector angle (median 0.64 → 0.56 from near-zonal to > 50°) while the orientation-free ratio
is nearly flat (0.73 → 0.69). The angle bins come from a smoothed orientation estimate and are
indicative only; the 27.5% vs 7.4% is the robust number.

**The fix: the monogenic (Riesz) envelope.** The Riesz transform is the isotropic
two-dimensional generalisation of the Hilbert transform (Felsberg & Sommer 2001). For a field
`f` it yields two quadrature components instead of one, and the local amplitude
`E = sqrt(f² + R₁f² + R₂f²)` equals the true envelope for a locally plane wave of *any*
orientation. On the sphere (SHTns; the probes used `spharm`): band-pass `f` in total wavenumber n; form
`χ_nm = f_nm / sqrt(n(n+1))`; take its gradient `(g_λ, g_φ)` on the unit sphere
(`synth_grad`); then `E = sqrt(f_b² + g_λ² + g_φ²)`. About 15 lines. It needs only `v`, no
background flow, and no choice of direction. As a by-product `atan2(g_φ, g_λ)` is the local
wavevector orientation, i.e. a per-pixel tilt estimate.

**It does not cost marker stability.** `scripts/diag_monogenic_marker_probe.py`, same case,
same smoothing and linker, thresholds set as the same fraction of each field's 99th percentile:

| | Zonal Hilbert | Monogenic |
|---|---|---|
| Per-step displacement, median / p95 / max | 79 / 157 / 917 km | 79 / 136 / **261** km |
| Steps > 300 km/h | 1.34% | **0.00%** |
| Longest track | 168 h (the whole window) | 101 h |
| Tracks ≥ 48 h | 4 | 5 |
| Atlantic packet | 303°E → 354°E at +0.99 °/hr | 313°E → 359°E at +0.99 °/hr |

**Decision.** The monogenic envelope becomes the default amplitude field. The zonal Hilbert
envelope is kept as a scorecard row, because it is what Souders used and what
`results/method_comparison_sweep.csv` was computed against. Three further layers handle
whatever tilt error remains:

1. *By construction:* extent, amplitude and tilt are read from the graph, never from the
   envelope. The envelope only places markers and labels nodes.
2. *By measurement — the tilt-bias monitor* (§5.3): at every graph node, the ratio
   E(node) / |v(node)| binned by the azimuth of the node's association-graph edges. The graph
   supplies the local tilt for free, so the envelope's orientation bias is measured on real
   data on every run, with no truth needed. A flat curve is the pass condition.
3. *By test:* scenarios S17, S18, S23 and S24 (§5.2), scored for both amplitude fields.

**Caveats, stated so they are not rediscovered.** (a) One literature search found no paper
applying the monogenic signal to Rossby wave packets; Wolf & Wirth (2015) document the tilt
failure of the Hilbert envelope and answer it differently. Whether this is new was not
established; Joy is better placed to know. (b) `v = ∂ψ/∂x` is itself orientation-biased: a wave
with a meridional wavevector component has a smaller `v` for the same streamfunction amplitude.
No envelope of `v` repairs that, and the graph shares it. (c) Where two wave trains cross, or at
an isolated vortex, the field is not locally a plane wave; the monogenic amplitude is still a
sensible local energy but its orientation is not meaningful there. (d) The transform needs a
global field. Hemisphere-only files are handled by even reflection, as `t21_truncate` already
does; the global files now on disk need nothing. (e) The total-wavenumber band (probe: n = 4–24
at T42) is a new parameter and is calibrated on the synthetic suite, not on real cases.

**Example outputs and the polar cut (2026-12-12).** `scripts/diag_riesz_examples.py` renders the
monogenic and zonal envelopes side by side (synthetic tilted packets; NH maps and Hovmöllers for
April 12–18 2011 only, so the G0 windows stay unseen), now computed with SHTns. Joy reviewed
the figures and confirmed `monogenic` as the default going into G0 (the G0 flip rule below is
unchanged). Findings:

- Synthetic, true peak 30 m/s: monogenic 29.7 at axis tilts 0°, 30° and 60°; zonal 27.2, 24.1,
  19.4 (the last broken into zonal bands). On real data the share of strong extrema with
  E/|v| < 0.5 is 4.9% (monogenic) vs 24.6% (zonal), with 1° area-averaged input.
- *Residual phase ripple.* The monogenic envelope keeps some carrier structure on real data:
  streaks parallel to phase lines in the Hovmöller. Share of envelope variance at zonal
  wavenumber ≥ 12 along 35–65°N: zonal 0.4%, monogenic n = 4–24 3.0%, n = 4–15 1.3%, n = 6–12
  1.1%; a synthetic plane-wave packet gives 0.4%, so the ripple comes from curved, short-crested
  real troughs, not the code. Narrowing the band cuts it but also the amplitude. Marker
  smoothing should remove most of it; the check that could fail is that monogenic markers on S01
  move at c_g and not c_p (scored at G2).
- *Polar spikes.* `v` is a vector component, so flow across the pole appears as spokes
  (v = U cos(λ − λ₀) on every small circle round the pole). The zonal band k ≥ 3 removes them;
  the isotropic band does not, and E is spuriously high at 75–85°N. Removing the input poleward
  of 80°N changes E at 70–75°N by 0.4 m/s median (max 3.6 m/s, against a typical E of 17 m/s),
  and at 50–65°N by 0.1 m/s. **Decision (Joy, 2026-12-12): no markers and no basin pixels poleward
  of 75° (`marker_lat_max`, §4.2 C2, §4.3); no input taper is needed.** The cut does not depend on the grid
  (regridding to HEALPix would leave the spokes in place); a true scalar such as eddy
  streamfunction or geopotential would remove it, and caveat (b) with it, but no file in
  `datasets/` has `u` or `z`.

---

## 4. Recommended design

### 4.1 Architecture

```
v(λ,φ,t) ─┬─► identify_rwps()  ──► extrema, clusters, association graph, paths   (unchanged)
          │        │
          │        └─► feature lineages (feature_tracks.py)                      (unchanged)
          │
          └─► amplitude field  E(λ,φ,t)      zonal Hilbert, k = 3–11             (promote)
                   │
                   ▼
              smoothing        space: T21 (or Gaussian fallback); time: 24 h     (promote)
                   │
                   ▼
              markers + basins per timestep: 0-dim persistence of superlevel sets (new)
                   │
                   ▼
              packet tracks    gated assignment with motion prediction;
                   │           merge/split events from basin containment          (new)
                   ▼
              attachment       node → packet, lineage → packet, path → packet     (new)
                   │
                   ▼
              diagnostics      c_g (marker track), c_p (lineages), handoffs,
                               lifecycle amplitude, graph-derived footprint       (new, small)
```

Everything above the "amplitude field" branch already exists and is not modified by default.

### 4.2 Component specifications

Module layout: `waper/tracking/packets/` with `amplitude.py`, `markers.py`, `linking.py`,
`attach.py`; public entry point `Waper.track_packets()` returning a `PacketTracks` object.

**C1 — amplitude field (`amplitude.py`).** Promote `compute_rwp_envelope`, `t21_truncate` and
`temporal_running_mean` from `scripts/method_comparison/masks.py`; `masks.py` then imports them
so the comparison sweep and the tracker share one implementation. Make them hemisphere-aware
(the script versions assume NH). Interface:

```python
class AmplitudeField(Protocol):
    def compute(self, v: xr.DataArray) -> xr.DataArray: ...   # same dims as v, units of v
```

Implementations: `Monogenic(total_wavenumbers=(4, 24), truncation=42)` — default (§3.6);
`ZiminZonal(wavenumbers=(3, 11))` — comparison row, kept for literature comparability;
`PeakHold(lon_window_km, lat_window_km)` — second comparison, evaluated in Phase 5. `Monogenic`
also returns the local orientation field. Its backend is **SHTns** (Joy, 2026-12-12, for
speed: all of April 12–18 2011 hourly in about 20 s). SHTns is not on conda-forge; it is a pip
source build against FFTW (`conda install -c conda-forge fftw`, then `pip install shtns`), so it
is an optional dependency of the packets module and tests skip without it, as the T21 tests do
now. The promoted `t21_truncate` moves to SHTns too, checked against the `spharm` output on the
existing `tests/test_method_comparison.py` cases, so one transform library serves both. Smoothing is a separate
function applied to any field: `smooth(E, spatial="t21" | "gaussian", hours=24)`. T21 needs a
global or reflected field and SHTns; the Gaussian fallback (σ ≈ 800 km, constant in km, so
the longitude width grows with latitude) must exist because SHTns is optional
(`tests/test_method_comparison.py` already skips without it).

**C2 — markers and basins (`markers.py`).** Per timestep, on the lat–lon grid with periodic
longitude: sort pixels by descending E and union-find them (0-dimensional persistence of
superlevel sets). A maximum survives as a **marker** if its persistence ≥ `h` and its value ≥
`floor`. Each pixel with E ≥ `floor` is labelled with the marker of the component it joined:
that labelling is the **basin** map. Pixels below `floor` are unlabelled. Pixels poleward of `marker_lat_max` (75°, either
hemisphere) are excluded before the union-find: they carry no marker and join no basin (§3.6,
polar spikes). Letting them join basins would let the spurious polar ring of high E bridge two
packets across the pole. Graph nodes there are reported unattached; packet extent still comes
from the graph (C5), so a packet reaching high latitude keeps its footprint. About 60 lines, no new
dependency; the probe script contains a working version of the marker half. Persistence is the
one knob that controls splitting versus merging of neighbouring packets, and it is a topological
simplification in the same spirit as the rest of WAPER.

*Hysteresis:* a marker that is linked to an existing track survives at a lower persistence
`h_keep < h` (default `h_keep = h/2`). Without it a packet whose prominence hovers at `h` blinks.

*Area weighting:* persistence is computed on E, not area, so no cos φ correction is needed, but
ties and distances in C3 must be great-circle.

**C3 — linking and events (`linking.py`).** Between consecutive timesteps solve one assignment
problem (`scipy.optimize.linear_sum_assignment`): cost = great-circle distance between a marker
at *t* and the track's predicted position (last position + last velocity × Δt; first step uses a
prior of 25 m/s eastward along the latitude circle); pairs outside the gate
`v_max · Δt + r0` are forbidden (`v_max` = 60 m/s, `r0` = 500 km). A track that finds no marker
coasts on its prediction for up to `max_gap_hours` (default 12 h) before it ends; coasted steps
are flagged.

Events are recorded, not inferred later:
- **merge** at *t*: track A ends, and A's last marker position lies inside the basin of
  surviving track B at *t*. Record `(t, A → B)`.
- **split** at *t*: track C is born inside the basin that track B owned at *t−1*. Record
  `(t, B → C)`.
- **genesis / lysis** otherwise.

The result is a set of tracks plus an event table: a DAG, with merges and splits explicit.
Nothing is discarded the way `get_track_paths` discards degree information.

**C4 — attachment (`attach.py`).** For each timestep, sample the basin map at every node of
`association_graph` (coordinates in `node["coords"]`):
- node → `packet_id` (nullable: a strong extremum in a low-envelope region is legitimately
  unattached and must be reported, not forced);
- identified path → `packet_id` by amplitude-weighted majority of its nodes, with the fraction
  recorded; a path whose nodes fall in two basins is flagged `straddles=True` (this is the
  identification-level weld, now visible and countable);
- feature lineage → sequence of `packet_id` over its life. A lineage changing packet is rare
  and interesting; a packet changing its strongest lineage is a **handoff**, i.e. downstream
  development made explicit.

**C5 — diagnostics.** Per packet track: `c_g` = least-squares slope of unwrapped marker
longitude (and latitude) against time, with standard error; `c_p` = the same estimator on each
attached lineage, measured like-for-like; handoff count and times; lifecycle series of marker
amplitude, attached-node count and graph-derived zonal extent. The footprint of a packet at *t*
is the union of the per-node hulls of its attached nodes (existing
`get_polygon_for_rwp_path` machinery), so extent remains tilt-robust and graph-defined.

**C6 — optional identification cut (Phase 3, behind a flag, default off).** Before
`get_ranked_paths`, drop pruned-graph edges whose two endpoints carry *different non-null*
packet labels. This is the edge-level envelope cut that `envelope_segmentation_proposal.md`
ended up recommending, with "different basin" replacing an absolute envelope threshold. It
attacks the 369°-wide paths at their source, and it shrinks the path-enumeration problem. It
changes identification output, so it ships off and is turned on only if the benchmark and the
existing method-comparison sweep both improve.

### 4.3 Parameters

| Parameter | Default | Basis | Status |
|---|---|---|---|
| `amplitude_field` | `monogenic` | probes §3.4, §3.6 | confirmed or flipped at G0, then fixed |
| `monogenic_wavenumbers` | total n = 4–24, T42 | probe §3.6 | calibrate on S01/S24, then freeze |
| `envelope_wavenumbers` (zonal row only) | (3, 11) | Souders; existing default | sweep in Phase 5 |
| `spatial_smoothing` | T21, Gaussian 800 km fallback | Souders | sweep T15–T42 |
| `smoothing_hours` | 24 | Souders | sweep 0–48 |
| `marker_floor` | 14 m/s | Souders minimum WPA | **must be lowered for subtropical/WD work**; expose, do not hard-code |
| `marker_persistence` (`h`) | 5 m/s | between the two probe settings | calibrate on synthetic S10 curve, then freeze |
| `marker_persistence_keep` | `h/2` | hysteresis | — |
| `marker_lat_max` | 75° (N and S) | polar spikes in the isotropic envelope, §3.6 | fixed (Joy, 2026-12-12) |
| `link_vmax` | 60 m/s | above any published c_g | — |
| `link_r0_km` | 500 | marker jitter allowance | — |
| `max_gap_hours` | 12 | half the smoothing window | S07 characterises it |

The operating-point divergence (`visualize.py` GT = 0.02 vs `WaperConfig` GT = 3e-5) is
unrelated to marker tracking but affects attachment statistics. Every benchmark run records the
full `WaperConfig` in its scorecard so results are never ambiguous about which was used.

### 4.4 What happens to existing code

| Component | Disposition |
|---|---|
| `tracking_graph.py`, `energy_overlap.py`, `Waper.track_rwps()` | Kept, unchanged, relabelled *legacy* in docstrings. It is the benchmark baseline. Removal is a separate decision after Phase 4 |
| `feature_tracks.py` | Kept unchanged; becomes the phase layer attached in C4 |
| `waper/io/` track tables | Gain `packet_tracks`, `packet_events`, and a nullable `packet_id` column on nodes, RWPs and lineages. Existing tables untouched |
| `scripts/diag_spine_probe.py`, Design A/B documents | Archived with a pointer to this plan |

---

## 5. Testing framework

The framework is the first deliverable, not the last. Four layers, cheapest first.

```
L1  synthetic scenarios      exact truth          seconds each     runs in CI
L2  metamorphic properties   no truth needed      minutes          CI (synthetic) + nightly (real)
L3  annotated real data      approximate truth    one-off + reruns dev / holdout split
L4  climatology vs Souders   distributional       hours            validation_strategy Layer 2, unchanged
```

### 5.1 The common interface

Every tracker is scored through one neutral table, so the legacy tracker, the new tracker and
anything built later are compared by identical code:

```
TrackSet.steps   : track_id, time, lon, lat, [lon_west, lon_east, lat_south, lat_north], amplitude
TrackSet.events  : time, kind ∈ {genesis, lysis, merge, split}, track_id, other_track_id
```

Adapters: `legacy_trackset(waper)` (tracking-graph paths, centres from
`rwp_info["weighted_longitude"/"weighted_latitude"]`) and `packet_trackset(packet_tracks)`.

### 5.2 L1 — synthetic scenario suite

Package `waper/synthetic/` (importable by tests, scripts and docs). A scene is a sum of packet
objects plus a background, rendered to an `xr.DataArray` shaped like real input, **together
with its truth tables**:

```
truth.packets   : packet_id, time, lon_c, lat_c, half_width_deg, amplitude, detectable
truth.lineages  : lineage_id, packet_id, time, lon, lat, signed_amplitude
truth.events    : time, kind, packet_id, other_packet_id
```

`detectable` is true when the packet's peak amplitude exceeds the scenario's stated detection
level. Steps within ±20% of that level are **don't-care**: a tracker is neither rewarded nor
penalised there. Without this, every threshold-crossing scenario scores noise.

**Three generator tiers.**

- **Tier K (kinematic).** Prescribed motion:
  `v = Σ_p A_p(t) · G((λ − λ_p(t)) / L_p(t)) · M((φ − φ_p(λ,t)) / W_p(t)) · cos(k_p(λ − λ_0) − ω_p t + τ_p(φ − φ_0))`
  with `λ_p(t) = λ_0 + c_g t`, `c_p = ω_p / k_p`, `τ_p` the tilt, `φ_p(λ,t)` the waveguide
  latitude. Truth is whatever was prescribed. Fast, fully controllable, physically crude.
- **Tier D (dispersive).** A superposition of zonal harmonics with the barotropic Rossby
  dispersion relation, `v = M(φ) · Re Σ_s a_s exp(i(sλ − ω(s)t))`,
  `c_p(s) = U − β a² cos²φ_0 / (s² + l²)`. Group velocity, spreading and chirp then *emerge*
  instead of being prescribed. Truth envelope is exact: `|Σ_s a_s exp(i(sλ − ω(s)t))|`. This tier
  is what makes "smearing" and "focusing" honest tests.
- **Tier B (backgrounds).** (i) red noise with a prescribed zonal spectrum and AR(1) memory, at a
  stated SNR; (ii) a stationary planetary-wave component (wavenumbers 1–3); (iii)
  **phase-randomised surrogates of real data** (Fourier phases scrambled in longitude–time per
  latitude, preserving the power spectrum). *Caveat that must stay attached to (iii):* narrowband
  random-phase noise still has an envelope and still forms transient "packets" by beating, so a
  surrogate is a realistic background to **inject** synthetic packets into and a null for
  *comparing duration distributions*; it is not a zero-false-alarm test. Zero-false-alarm tests
  use (i).

**Scenario catalogue.** Each scenario is a named, seeded, parameterised function in
`waper/synthetic/scenarios.py`, frozen in `benchmarks/scenarios.yaml`. "Kind" is **P** (pass/fail
against a bar), **C** (a curve is reported: the bar is that the curve is recorded, and later
runs must not regress it) or **X** (characterisation only: behaviour is documented because the
right answer is genuinely ambiguous).

*A. Propagation — does the tracker follow the packet rather than the wave?*

| ID | Scenario | What it stresses | Kind |
|---|---|---|---|
| S01 | Single packet, c_g > c_p. Crests are born at the leading edge and die at the trailing edge | **Downstream development.** One identity must persist through complete turnover of its crests and troughs | P |
| S02 | c_g = c_p (non-dispersive control) | Sanity; phase and group estimators must agree | P |
| S03 | Stationary phase (c_p = 0), envelope moving east | Quasi-stationary wave with propagating energy | P |
| S04 | Retrograde phase (c_p < 0), eastward group | Long waves; sign handling in every speed estimator | P |
| S05 | Stationary envelope (c_g = 0) with eastward phase | Must be tracked, not silently dropped by an eastward-motion prior | P |
| S06 | Tier-D packet with realistic dispersion | c_g recovered from an emergent, not prescribed, envelope | P |

*B. Amplitude and thresholds — the knife-edge problems.*

| ID | Scenario | What it stresses | Kind |
|---|---|---|---|
| S07 | **Per-crest flicker.** Each crest/trough carries its own AR(1) amplitude factor, so individual extrema dip below `node_pruning_threshold` for 1–3 steps while the packet stays strong | Identification thresholds crossed repeatedly by individual features. Packet identity must not fork or end. Sweep flicker depth | C |
| S08 | **Whole-packet fade and return.** Packet amplitude drops below the detection floor for τ hours, then recovers | Is it the same packet? Ambiguous by construction. Sweep τ; report the τ at which identity breaks; assert it equals `max_gap_hours` | X |
| S09 | Genesis from zero, growth, decay to zero | Genesis and lysis timing error against the threshold-crossing truth | P |
| S10 | Crest/trough asymmetry (troughs 1.5–2× deeper) | Skewed fields; centre bias of any amplitude-weighted estimate | P |
| S11 | Pulsing: amplitude oscillates with period ≈ (c_g − c_p)⁻¹ half-wavelength, mimicking energy handoff between neighbours | The "centroid zigzag" that Souders smoothed away | P |
| S12 | Amplitude ramp across the subtropical range (peak 8–15 m/s) | Weak packets relevant to WD work; threshold scaling | C |

*C. Multiple packets — welding and fragmentation.*

| ID | Scenario | What it stresses | Kind |
|---|---|---|---|
| S13 | **Two packets on one waveguide**, equal c_g, separated by an amplitude valley. Sweep separation and valley depth | **The welding test.** Produces the separability curve that calibrates `marker_persistence` | C |
| S14 | Fast packet overtakes slow packet | Merge event detected, at the right time; surviving identity is the stronger | P |
| S15 | One packet's envelope bifurcates into two with different c_g | Split event detected; parent identity follows the stronger child | P |
| S16 | **Two waveguides** (30°N and 60°N), independent packets passing at the same longitudes | No welding across latitude | P |
| S17 | **One packet spanning two waveguides**: meridionally extended crests (25–65°N) with phase tilt, or phase-locked on both jets | Must be one packet. With S16 this asks the tracker to tell "coincident" from "connected"; report how it decides | X |
| S18 | **Waveguide transfer**: packet centre migrates 60°N → 30°N while travelling east | Latitude gate in linking; identity through a jet change | P |
| S19 | Dense scene: 5–6 packets, random births and deaths | Aggregate MOT metrics under crowding | P |

*D. Shape change — smearing, focusing, meanders.*

| ID | Scenario | What it stresses | Kind |
|---|---|---|---|
| S20 | **Smearing**: Tier-D packet spreads and weakens under dispersion; wavenumber chirps along it | Extent growth without a spurious split; lysis timing as amplitude falls through the floor | P |
| S21 | **Focusing**: S20 run backwards in time | Extent collapse without a spurious merge. Doubles as the time-reversal property | P |
| S22 | Meridional squeeze and release: waveguide width W(t) narrows then widens | Amplitude concentration with constant energy | P |
| S23 | **Meandering waveguide**: jet with a stationary meander of ±15° latitude | Zonal-Hilbert weakness. The pre-registered trigger for §3.5 | C |
| S24 | Strong tilt (SW–NE and NW–SE), and tilt changing in time | The case the graph footprint exists for; envelope markers must still be stable | P |
| S25 | Wavenumber drift 5 → 8 along the path | Band-pass edges of the Hilbert filter | P |
| S26 | Extremes of length: circumglobal wave train (wavenumber 5 all the way round) and a single trough–ridge couplet | No wrap bug at 360°; the 2-node floor (`rwp_graph.py:544`) | X |

*E. Things that are not packets.*

| ID | Scenario | What it stresses | Kind |
|---|---|---|---|
| S27 | Red noise only | False-alarm rate: no track ≥ 48 h | P |
| S28 | Isolated stationary vortex (cut-off low), no wave train | Graph gives one strong node; envelope gives a weak blob. Document what is reported | X |
| S29 | Stationary planetary waves (k = 1–3) plus one transient packet | Planetary waves ignored, packet tracked | P |
| S30 | Synthetic packets injected into a real-data surrogate, SNR swept | Recall and identity continuity of the injected packets in realistic clutter | C |

*F. Geometry and sampling.*

| ID | Scenario | What it stresses | Kind |
|---|---|---|---|
| S31 | Packet crossing 0°/360° and the dateline | Wraparound in every distance and unwrap | P |
| S32 | High-latitude packet (centre 72°N) | Converging meridians; constant-km windows | P |
| S33 | Southern-hemisphere mirror of S01 and S14 | Hemisphere flag, sign conventions | P |
| S34 | One continuous scene sampled at 0.25°/1°/2.5° and 1 h/3 h/6 h | Resolution invariance, with truth | P |
| S35 | Missing timestep and a duplicated timestep | Irregular time axes fail loudly or are bridged, never silently mis-tracked | P |

*G. The zoo.* `random_scene(seed)` draws 2–6 packets with parameters from literature ranges
(zonal wavenumber 4–9, c_g 15–35 m/s, c_p 0–15 m/s, half-width 20–50° longitude, peak 15–50 m/s,
lifetime 2–10 days) over a Tier-B background, with random merges and fades. Two hundred seeds at
2.5°/6 h run in minutes and give the aggregate scorecard. Seeds 0–99 are the development set;
seeds 100–199 are scored once per phase and never inspected individually.

**Generator self-tests** (so the truth can be trusted): truth c_g of every Tier-K scene equals
the least-squares slope of its own truth centres; the Tier-D exact envelope peaks where the
numerical Hilbert envelope of the rendered field peaks; rendering is deterministic for a seed;
every scenario's truth tables satisfy schema and monotone-time checks.

### 5.3 Metrics

`waper/evaluation/`. Truth packets and tracker objects are matched per timestep by an assignment
on great-circle distance, valid only if the tracker centre lies inside the truth packet's extent
(|Δλ| ≤ half-width, |Δφ| ≤ 15°).

| Metric | Definition | Diagnoses |
|---|---|---|
| Detection recall / precision | matched steps ÷ detectable truth steps; ÷ tracker steps | missing or invented packets |
| **Fragmentation** | distinct tracker ids per truth packet, minus one | threshold flicker, gaps |
| **Weld rate** | fraction of tracker tracks matched to more than one truth packet outside truth merge events | over-connection |
| ID switches | changes of matched tracker id along a truth packet | identity instability |
| IDF1 | identity-level F1 from the optimal track-to-track assignment | one headline number |
| Track POD / FAR | truth track detected if one tracker id covers ≥ 50% of its detectable steps; tracker track false if < 50% of its steps match any truth | comparable with Souders |
| Kinematic error | c_g and c_p relative error; centre RMSE; genesis and lysis time error | physical fidelity |
| Event F1 | merges and splits matched within ±12 h | DAG correctness |
| Jump fraction | steps whose displacement exceeds `v_max · Δt` | needs no truth: usable on real data |
| **Tilt-bias monitor** | E(node) / |v(node)| at graph nodes, binned by the azimuth of the node's association-graph edges; also the share of nodes with ratio < 0.5 | orientation bias of the amplitude field; needs no truth (§3.6) |

**L2 — metamorphic properties** (`waper/evaluation/metamorphic.py`). Each runs the tracker
twice and scores agreement between the two outputs with the same IDF1 machinery, treating one
run as truth. They are the seven properties of §2.4: M1 noise (σ = 1 m/s), M2 temporal
subsampling, M3 spatial coarsening, M4 longitude roll, M5 time reversal, M6 sub-window, plus M7
joint amplitude-and-threshold scaling and M8 hemisphere mirror. They run on synthetic scenes in
CI and on real data (a fixed 10-day slice of `validation.nc`) as `slow` tests.

### 5.4 L3 — annotated real data, and the role of an LLM annotator

**Assessment of the idea.** Asking a vision model to annotate individual v-wind fields is the
weakest form of the idea, for three reasons: a single field carries identification information
but almost no tracking information; vision models are poor at precise localisation on dense
contour maps; and there is no way to know how wrong the labels are. But the idea becomes sound
with three changes.

1. **Annotate space-time, not fields.** The classical human instrument for packets is the
   Hovmöller diagram (longitude × time, v or |v| averaged over a latitude band), where a packet
   is a tilted band and its slope is c_g. Each annotation panel is a 10-day Hovmöller with a
   labelled 10°/12 h grid, next to a strip of 6-hourly maps for the same window.
2. **Prefer verification to generation.** Models are far more reliable at judging a proposal
   than at drawing one. Two task types:
   - *Tracing (blind to tracker output):* "list each packet as a start (lon, time), end
     (lon, time) and a confidence". Coarse by design: ±10° and ±12 h is enough to match tracks
     that are 40–100° wide.
   - *Judging (shown tracker output):* "is the outlined object one packet, more than one, or
     not a packet?" and "are the highlighted objects in these two frames the same packet?" The
     answers directly estimate weld rate and ID-switch rate on real data.
3. **Calibrate the annotator against synthetic truth before trusting it.** Render synthetic
   scenes (S19, S30, the zoo over surrogate backgrounds) with exactly the real-data rendering
   code, run the annotator on them, and score it with §5.3. The synthetic suite is therefore
   also the annotator's exam. This is the step that turns "Sonnet said so" into a measurement
   with an error bar.

**Protocol.**
- Annotator: Sonnet, dispatched as Claude Code subagents (`model: "sonnet"`) that read the
  rendered PNGs and write JSON conforming to a fixed schema. No API key or new dependency is
  needed for this route. If a scripted API pipeline is preferred later, load the `claude-api`
  skill before writing it.
- Three independent passes per panel with different colour maps and panel offsets; a label is
  kept only if at least two passes agree (centres within 15° and 18 h). Disagreements go to Joy.
- **Gold subset:** Joy labels two dev windows and two holdout windows by hand (roughly two hours
  total) and audits a random 15% of accepted labels.
- **Admission gate for the annotator:** track-level F1 ≥ 0.8 on rendered synthetic scenes *and*
  F1 ≥ 0.7 against Joy's gold windows. If it fails, tracing labels are discarded, the gold subset
  becomes the whole L3 truth set, and the annotator is used for judging tasks only.
- Labels live in `benchmarks/annotations/*.jsonl`, each line carrying dataset, window, render
  hash, prompt hash, model id, pass number and adjudication status.

**Splits, fixed now.**

| Split | Data | Use |
|---|---|---|
| Development | `forecast_bust_hourly.nc` (April 2011, NH); `validation.nc` NH, Jan–Feb 2024; ERA5 hourly **Apr–Dec 2024**, both hemispheres; `event_winds_abs_2.nc` | everything |
| Holdout | `validation.nc` NH, March 2024; `validation.nc` **SH**, Jan–Mar 2024; ERA5 hourly **Jan 2025 – Jun 2026**, both hemispheres; `event_winds_abs_1.nc` (already the pre-registered holdout of 2026-08-13) | scored once at Gate G4, by a run whose config hash is committed beforehand |

The 2025-onward seal was **confirmed by Joy on 2026-11-14.** Nothing dated 2025-01-01 or later
is opened, plotted or scored before Gate G4.

No multi-decade record is on disk. A Copernicus CDS download of 1979–2023 was started and then
cancelled on Joy's instruction ("we'll work from ARCO"). If Layer 4 (climatology against
Souders, 1979–2010) later needs one, the same ARCO per-level files reach back to 1940:
`scripts/download_era5_arco.py --start 1979-01-01 --end 2010-12-31` would transfer about
580 GB and, at the 3–5 MB/s measured on 2026-11-14, take roughly two days. That is a decision
for when Layer 4 is reached, not now.

**Extended data, downloaded 2026-11-14** (all under `datasets/era5_300hPa/`, git-ignored):

| Path | Content | Source and script |
|---|---|---|
| `1deg_hourly/v300_YYYYMM.nc` | `v` at 300 hPa, hourly, global, Apr 2024 – Jun 2026. 1° by 4× block mean of the 0.25° analysis (180 × 360, latitudes 89.625 … −89.375). Dims `valid_time, latitude, longitude`; no `pressure_level` | public ARCO-ERA5 bucket, per-level daily files; `scripts/download_era5_arco.py` |
| `0p25_windows/v300_YYYYMMDD.nc` | the untouched 0.25° daily files for 1–10 Jul 2024 and 1–10 Dec 2024 (both inside the development period), for the resolution-invariance tests | same |

Two things the loader of Task 0.4 must handle: the raw 0.25° files changed layout during the
archive's life (`time` and no level dimension in 2024, `valid_time` plus a singleton
`pressure_level` by 2026; the 1° monthly files are already normalised to `valid_time`); and
`validation.nc` (Jan–Mar 2024, 0.25°) joins the hourly record only after the same 4× block
mean. `u` was not downloaded.

The download finished on 2026-11-14 and was checked: 27 monthly files, no `FAILED` line in
`download_v.log`, every month with the right number of hourly steps on the 180 × 360 grid
(longitudes 0.375 … 359.375), and all 20 raw 0.25° files present. For the sealed months that
check read file headers and the time coordinate only; field values were read only for
Apr–Dec 2024, which contain no missing values. The script is resumable and can simply be re-run.

One thing left unexamined on purpose: the monthly files for Mar–Jun 2026 are about 25% smaller
than the others and carry GRIB-style variable attributes, so the source changed format around
1 March 2026. Whether that changes the values (precision, packing) cannot be looked at without
opening sealed data. At Gate G4, before scoring, compare the field's spectrum and value
quantisation across that boundary and say what was found.

The southern hemisphere and the eighteen sealed months are the valuable holdout: different
seasons, different waveguide geometry, never looked at. Phase 0 must confirm what the `_abs_` in the two
`event_winds_abs_*` names means before either is used (if the fields are |v|, both are unusable
for tracking).

### 5.5 The scorecard

One command, one artefact:

```
python -m benchmarks.run --tracker {legacy,packets} --suite {synthetic,metamorphic,real-dev}
    → benchmarks/results/<date>-<tracker>-<suite>.json   (+ a markdown table)
```

Committed baselines live in `benchmarks/baselines/`. The fast synthetic subset (2.5°, 6 h,
P-kind scenarios and 20 zoo seeds) runs under `pytest -m "not slow"`; the rest is `slow`.

---

## 6. Acceptance bars

Frozen at approval of this plan, before the new tracker exists. They are a priori judgements,
anchored where possible to Souders' reported POD ≈ 93% / FAR ≈ 20%. **A missed bar is recorded
in `assessments/` as a result. It is not grounds for moving the bar.**

*Amended 2026-12-23 by Joy's decision at Gate G1: S13 and S16 also require that both packets are
found, since a weld rate of 0 can be met by missing them. S19 and S29 had no bar and now have one.*

| Suite | Bar |
|---|---|
| S01–S06, S09–S11 | exactly one tracker track per truth packet (fragmentation 0, weld 0); c_g within ±10%; centre RMSE ≤ 5° longitude |
| S07 flicker | fragmentation 0 and ID switches 0 with up to half the nodes below `node_pruning_threshold` at any step |
| S13 welding | both packets found and weld rate 0 for valley depth ≥ 50% and separation ≥ 1.5 packet widths; full curve recorded |
| S14, S15 | event detected within ±12 h; no extra tracks |
| S16, S18 | no cross-waveguide weld; S16: both packets found; S18: identity kept through transfer |
| S19 crowding | the zoo bars, for each seed |
| S29 planetary waves | as S01 |
| S20–S22, S24, S25 | fragmentation 0, weld 0 |
| S27 | zero tracks ≥ 48 h in 60 simulated days |
| S31–S35 | identical scores to their un-wrapped / NH / regular twins within 2% |
| Zoo, seeds 100–199 | IDF1 ≥ 0.85; track POD ≥ 0.90; track FAR ≤ 0.20 |
| Metamorphic M1–M8, synthetic | agreement IDF1 ≥ 0.95 |
| Metamorphic M1–M6, real | agreement IDF1 ≥ 0.85; jump fraction ≤ 2% |
| L3 holdout | track POD ≥ 0.80, FAR ≤ 0.30 against adjudicated labels; reported with the annotator's own measured error |

---

## 7. Implementation plan

Five phases, each ending at a gate. Work test-first (`superpowers:test-driven-development`).
Commit per task. Run `pytest` directly (the environment is pre-activated), plus `ruff check .`
and `mypy waper` before each commit. Effort figures are rough.

### Phase 0 — ground truth about the starting point (≈ 2 days)

- **0.1** Record this decision: new `assessments/2026-11-14.md` (verdict, the three causes of
  §2.2, the probe table of §3.4) and the register changes of §8. Requires Joy's approval of §9. *Done 2026-12-12.*
- **0.2** Turn the three probes (`scripts/diag_envelope_marker_probe.py`,
  `scripts/diag_tilt_probe.py`, `scripts/diag_monogenic_marker_probe.py`) into one logged
  experiment: lint-clean, area-average instead of subsample, T21 smoothing, both amplitude
  fields side by side, and `datasets/experiments/2026-11-XX-envelope-marker-probe.md` in the
  house format.
- **0.3** Inspect the 168 h Zimin track and the Atlantic marker's end (Apr 14 ~15Z) on maps and a
  Hovmöller; state in the assessment whether each is one packet. Joy reads the figures.
- **0.4** Data audit: confirm units and sign of `event_winds_abs_{1,2}.nc`; confirm
  `validation.nc` time axis (2184 hourly steps, a stray December step) and write a loader that
  yields NH and SH slices with the `valid_time` / `pressure_level` handling already in
  `scripts.method_comparison.run_sweep.load_dataset()`.

**Gate G0 — the probe repeated on untouched data.** Windows: April 2011 outside Apr 12–18, and
`validation.nc` NH January 2024. Run for both `monogenic` and `zimin_zonal`. Default-field rule,
fixed here: `monogenic` stays the default if it passes the bars below; if it fails them and
`zimin_zonal` passes, the default flips and the flip is recorded in `assessments/`. Bars, fixed
here: jump fraction (> 300 km/h) ≤ 5%; no marker
track longer than 25 days; median markers per timestep between 1 and 8; ≥ 80% of track speeds
eastward. If G0 fails, stop and write it up; do not proceed to Phase 2. Phase 1 proceeds
regardless, because the benchmark is needed whichever tracker is built.

### Phase 1 — the test bed, and the legacy baseline (≈ 1 week)

- **1.1** `waper/synthetic/`: packet primitives (Tier K), truth tables, renderer to
  `xr.DataArray` with the dimension names `WaperConfig` expects. Generator self-tests.
- **1.2** Tier D (dispersive) and Tier B (red noise, planetary waves, surrogates).
- **1.3** Scenario catalogue S01–S35 and `random_scene`; `benchmarks/scenarios.yaml`. Replace the
  ad hoc synthetic fields in `tests/conftest.py` and `tests/test_benchmark.py` only where it is
  a pure simplification.
- **1.4** `waper/evaluation/`: `TrackSet`, matching, the metrics of §5.3, metamorphic runners.
  Each metric is unit-tested on hand-built `TrackSet`s with known answers (a perfect tracker,
  a welded one, a fragmented one, an ID-switching one).
- **1.5** `legacy_trackset` adapter and `benchmarks/run.py`. Commit the legacy scorecard as
  `benchmarks/baselines/legacy.json`.

**Gate G1 — the suite can fail the thing we know is broken.** The legacy tracker must score a
non-zero weld rate on S13 and non-zero fragmentation on S07. If it passes them, the scenarios
are too easy and are hardened before anything else happens. Joy reviews the legacy scorecard:
it is the first quantitative statement of the problem this project has had.

### Phase 2 — packet tracker (≈ 1 week, requires G0)

- **2.1** `amplitude.py` (C1): the spherical monogenic envelope (unit-tested on rotated
  synthetic packets: recovered peak within 5% for axis tilts 0–60°), plus the promoted zonal
  envelope helpers, hemisphere-aware, Gaussian fallback,
  `masks.py` re-pointed; existing `tests/test_method_comparison.py` stays green.
- **2.2** `markers.py` (C2): persistence markers and basins, periodic longitude, hysteresis.
  Unit tests on analytic fields (two Gaussians at controlled separation and valley depth).
- **2.3** `linking.py` (C3): assignment, prediction, gap coasting, event table.
- **2.4** `Waper.track_packets()`, `PacketTracks`, `packet_trackset` adapter, config fields of
  §4.3 with YAML round-trip (`tests/test_config_yaml.py` pattern).
- **2.5** Calibrate `marker_persistence` on the S13 curve using zoo seeds 0–99 only; freeze it.

**Gate G2** — the synthetic bars of §6 (all but the anatomy-dependent ones) and the synthetic
metamorphic bars. Scorecard committed next to the legacy one.

### Phase 3 — attachment and anatomy (≈ 1 week)

- **3.1** `attach.py` (C4): node, path and lineage attachment; `straddles` flag.
- **3.2** Diagnostics (C5): `c_g`, like-for-like `c_p`, handoffs, lifecycle series, packet
  footprint from attached nodes. Scored against `truth.lineages` on S01–S06 and S11.
- **3.3** `waper/io/`: `packet_tracks`, `packet_events`, nullable `packet_id` columns; catalogue
  round-trip tests in the `tests/io/` pattern.
- **3.4** C6, the identification cut, behind `segment_paths_by_packet=False`. Measure with the
  flag on: `straddles` rate, path-width distribution, and the method-comparison sweep.

**Gate G3** — S01 reports c_g and c_p each within ±10% with c_g > c_p, and at least three
handoffs; anatomy tables round-trip. The C6 flag decision is Joy's, on the measured numbers.

### Phase 4 — real data (≈ 1–2 weeks)

- **4.1** Metamorphic suite on real data (`slow`), both trackers.
- **4.2** Rendering code for Hovmöller panels and map strips, shared by real and synthetic data.
- **4.3** Annotator calibration on rendered synthetic scenes; Joy's gold windows; admission gate
  (§5.4).
- **4.4** Development-split annotation and scoring; iterate on the tracker using dev only.
- **4.5** Commit the config hash, then run the holdout once.

**Gate G4** — the real-data bars of §6. Result recorded in `assessments/` whatever it is.

### Phase 5 — decisions the benchmark now makes possible (≈ 3 days)

- **5.1** Amplitude-field comparison: `monogenic` vs `zimin_zonal` vs `peak_hold`, the
  tilt-bias monitor for each, and the smoothing sweeps of §4.3, as scorecard rows.
- **5.2** Evaluate the streamline trigger of §3.5 from S23 and the annotated breaks.
- **5.3** Subtropical operating point: S12 and a lower `marker_floor`, feeding the WD plan.
- **5.4** Documentation resync (`architecture_and_algorithm.md`), amendments to
  `validation_strategy_plan.md` (Layer 2 duration and propagation statistics computed from
  packet tracks) and the WD and regime plans (provenance traced through `packet_events`).
- **5.5** Decide the fate of the legacy tracking graph.

### Rules for the implementer

1. Do not retune the legacy tracker. It is a baseline.
2. Do not change identification defaults. C6 ships off.
3. Do not build the streamline transform, Design A's profile fit or Design B's union graph.
4. Never look at zoo seeds 100–199 individually, and never tune on the holdout split.
5. Never move a bar after seeing a result. Record the miss and ask.
6. If a gate fails, stop at the gate and write the assessment entry. Do not carry on to the next
   phase to "see if it sorts itself out".
7. Read `assessments/README.md` (the register) before proposing any fix to continuity or
   over-extension.

---

## 8. Changes to the do-not-retry register

Entered in `assessments/README.md` at Task 0.1 (2026-12-12).

**New rows.**

| Approach | Rejected | Why |
|---|---|---|
| Using the footprint-overlap tracking graph as packet identity, or tuning its gates to stop welding | 2026-11-14 | Structural. The linked objects (`get_ranked_paths` output) flip between 2 and 13 nodes from hour to hour, so every gate trades welds for fragments. See `tracking_reset_plan.md` §2.2 |
| Estimating group velocity from a fitted amplitude profile along a single timestep's path (Design A §3.3) | 2026-11-14 | The de-welded packet has a median of 2 nodes; 7.7% of steps can support the fit. See the 2026-08-13 spine-probe log |
| Judging a tracking design on the April 2011 "purple reaches 40°E" goal | 2026-11-14 | The target was a goal, not a measurement, and one case cannot be tuning set, acceptance test and gate at once |

**Clarified rows** (the rejections stand; their scope is made explicit so this plan is not read
as violating them).

- *Thresholding the Zimin envelope in 2-D to define RWP extent* — still rejected. This plan
  never derives extent from the envelope. Basins label graph nodes; extent is the union of
  per-node graph footprints.
- *Full graph-watershed segmentation* — still rejected as a post-hoc walk over assembled paths.
  C6 applies the cut at the edge-pruning stage, which is where that row says it belongs.

---

## 9. Decisions needed from Joy

> **Status 2026-11-14:** Joy approved decisions 1, 2, 3, 5 and 6 as written (the southern
> hemisphere of `validation.nc` is sealed with the rest of the holdout). Decision 4 is
> accepted on the condition that labelling is done in a Panel annotation app built into
> `waper`, reusable on any dataset; its design is being brainstormed separately.

1. **Approve the reversal.** On 2026-08-13 a graph-native spine was preferred over an envelope
   spine. This plan goes back to an envelope-derived identity, restricted to marker locations,
   with the graph keeping anatomy, extent and both velocities. §3.3 and §3.4 are the argument.
2. **Retire the purple goal** as an acceptance criterion. April 2011 becomes one annotated case
   among many, and what its Atlantic packet "should" do is settled by your reading of the Task
   0.3 figures.
3. **Confirm the holdout split** of §5.4. *Partly decided 2026-11-14:* ERA5 from January 2025
   onward is sealed. Still open: that the southern hemisphere of `validation.nc` has not been
   inspected and can be sealed as well.
4. **Commit about two hours** to the gold annotation windows and the 15% audit (§5.4). Without
   it the LLM labels have no error bar and L3 should be dropped rather than run uncalibrated.
5. **Accept the bars of §6** or change them now. After approval they move only by a recorded
   decision of yours.
6. **Amplitude field:** agree that the monogenic envelope is the default (§3.6), with the zonal
   Hilbert envelope as a comparison row, and that the streamline transform stays unbuilt unless
   the trigger of §3.5 fires.

---

## 10. Risks

| Risk | Likelihood | What happens then |
|---|---|---|
| Marker tracks drift slowly between adjacent packets (the unexamined 168 h track) | Medium | Task 0.3 looks first. S13 and S19 measure it. Mitigation is a higher persistence or a basin-overlap term in the linking cost |
| 24 h smoothing blurs fast merges and short-lived packets | Medium | S14 and S09 timing errors quantify it; the smoothing sweep in 5.1 picks the trade-off |
| Subtropical packets sit below a 14 m/s floor | High for WD work | Known and exposed as a parameter; S12 and Task 5.3. Not a blocker for the midlatitude tracker |
| Synthetic scenes are too clean, bars pass, real data fails | Medium | Tier-B surrogate backgrounds, the metamorphic suite on real data, and L3 exist for this. G1 guards the opposite failure |
| The LLM annotator is not accurate enough | Medium | Measured, not assumed (admission gate). Fallback is Joy's gold subset plus judging tasks only |
| Residual tilt error in the amplitude field | Low with the monogenic default (§3.6) | the tilt-bias monitor on every run; S17, S18, S23, S24; then the trigger of §3.5 |
| The monogenic band or the reflection for hemisphere-only files introduces artefacts | Low–medium | band calibrated on synthetic scenes; unit test of 2.1; global data now on disk avoids reflection |
| Scope creep back into design documents | High, on the record | Rules 3, 5 and 6 of §7; gates end in an assessment entry, not a new design |

---

## 11. Code facts verified for this plan (2026-11-14)

- `get_ranked_paths` enumerates `nx.all_simple_paths` for every eastward source–sink pair, ranks
  by summed weight, accepts greedily (`waper/identification/rwp_graph.py:424–471`); paths of
  length ≥ 2 are kept (`:544`).
- `build_tracking_graph` adds an edge for every positive entry of `overlap_energies`
  (`waper/tracking/tracking_graph.py:57–67`); `get_track_paths` is a longest-summed-weight DP
  followed by a greedy independent set (`:157–191`).
- The energy raster is 500 km disks of `scalar²` around path nodes only
  (`waper/interface/api.py:349–361`, `rwp_polygon.energy_disks`).
- Envelope helpers live in `scripts/method_comparison/masks.py` (`compute_rwp_envelope`,
  `t21_truncate`, `temporal_running_mean`) and assume the northern hemisphere.
- All files in `datasets/` contain the single variable `v`. `validation.nc`: 2184 hourly steps,
  2024, global 0.25°, time coordinate `valid_time`, singleton `pressure_level`.
  `forecast_bust_hourly.nc`: all of April 2011, hourly, 0–90°N, 0.25°.
- Environment (`/Users/joymonteiro/miniconda3/envs/waper`, Python 3.12): `spharm` 1.0.9 present;
  SHTns 3.8 installed 2026-12-12 (pip build against conda-forge `fftw`);
  `scikit-image`, `hypothesis` and `anthropic` absent. Nothing in this plan requires them.
  `cdsapi` 0.7.7 was installed on 2026-11-14 for a climatology download that was then cancelled;
  it is unused.
