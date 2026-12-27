# DRAFT amendment to `tracking_reset_plan.md`: marker relocations and phase-locking

> **Status: draft, not approved.** Written 2026-12-13 for Joy. Nothing here is in force until
> Joy approves it; once approved, the text below is folded into the plan and the plan's status line
> gains "amended 2026-12-13". Evidence: `datasets/experiments/2026-12-13-marker-relocations.md`
> (exploration on Apr 12–18 2011 only).

## Why

Two findings from the 2026-12-13 probe bear on the plan:

1. **Relocations.** A marker is the highest point of a high-E region. When two bumps of one
   region differ by less than h, the highest point can jump 1100–2600 km between two hours.
   C3 as specified cannot follow that jump: its gate is 716 km at Δt = 1 h (1 of 14 observed hops
   fit) and 1796 km at Δt = 6 h (9 of 14 fit). So identity breaks, and it breaks differently at
   different time steps. Joining every relocation is not safe either: 6 of 14 are 11–19° jumps in
   latitude, and persistence has never been tested across waveguides.
2. **Phase-locking (conjecture).** At T21 the monogenic marker keeps the sign of v at its
   position (0.4 sign changes per 100 h, against about 2 expected for a marker moving with the
   energy) and sits where |v| is 84% of its local maximum. At T15 it changes sign 1.8 times per
   100 h. Relocations are the jumps of a marker that otherwise rides one ridge or trough.

The probe also found that identification's pruned association graph tells the two kinds of
relocation apart. Within one timestep, the extrema under the two ends of a relocation are at most
one edge apart in 7 of 14 cases, against 8% of pairs of distinct markers. By direction, that is
6 of 8 along-waveguide hops and 1 of 6 meridional ones. The count is unchanged at ±1 h in 12 of
14 cases.

This uses the edges of a single timestep's pruned graph. It does not use the footprint-overlap
tracking graph or the identified paths across time, which the register rejects (row of
2026-11-14).

## Proposed changes

### A1. §4.2 C3 — a fourth event type

Add after "split":

> - **relocation** at *t*: track B has no marker at *t*, track C is born at *t*, and B's last
>   position lies in C's basin at *t* in the region within `h` of C's peak (the split B → C and
>   the merge B → C of the same step). Record `(t, B → C, hop_km, Δlat, Δlon, graph_edges)`.
>   Here `graph_edges` is the number of pruned-graph edges between the **carriers** of the two
>   positions. A position's carrier is the pruned-graph node at *t* nearest to it among the nodes
>   C4 attaches to C's basin. `graph_edges` is null where either position has no carrier.
>   Relocations are always recorded.
>
> Whether C continues B's identity is set by `relocation_join`:
> - `off`: C is a new track (default until the benchmark decides);
> - `basin`: always;
> - `basin+graph`: only if `graph_edges ≤ relocation_max_edges`.
>
> A continued track flags the step as a relocation, and C5 reports hops separately from
> continuous motion.

### A2. §4.3 parameters

| Parameter | Default | Basis | Status |
|---|---|---|---|
| `relocation_join` | `off` | 2026-12-13 probe | set at G2/G3 by S11b, S16, S17 and M2 |
| `relocation_max_edges` | 1 | 2026-12-13 probe (a fit on 14 cases) | calibrate on S11b, S16, S17 |

Change the `spatial_smoothing` row's status from "sweep T15–T42" to "calibrate with the monogenic
band on S01 + S10 in Phase 2 (A3); candidates T10, T15, T21 and Gaussian 800 km; then freeze".

### A3. Phases 2 and 5 — calibrate smoothing before persistence

- **2.1** gains: calibrate `spatial_smoothing` together with `monogenic_wavenumbers` on S01 with
  the S10 trough/ridge asymmetry. Metrics: c_g error, and the phase-lock rate (A5) against its
  truth value 2(c_g − c_p)/λ. Freeze smoothing first.
- **2.5** then calibrates `marker_persistence` on S13, **and on S16/S17** (A4). Smoothing changes
  valley depths, so h must be calibrated after smoothing is fixed.
- **2.3** records relocation events with `hop_km`, Δlat and Δlon. `graph_edges` needs C4
  attachment, so `basin+graph` arrives in **Phase 3** and is scored at G3. G2 scores `off` and
  `basin`.
- **5.1** loses the spatial part of the smoothing sweep; the 0–48 h time sweep stays.

### A4. §5.2 scenarios

- **New S11b** (P): one packet, c_g > c_p, troughs 1.5× deeper than ridges (S10), with amplitude
  pulsing so that the envelope's highest bump moves by half a wavelength (≥ 1000 km, beyond the
  hourly gate) between consecutive steps. Expected: one identity, relocations recorded. Run at
  Δt = 1 h and 6 h.
- **S16** gains: no relocation may join the two waveguides. **S17** gains: relocations between
  the waveguides of a packet that spans both are joined. Report `graph_edges` in both. These two
  are the "coincident vs connected" pair that S17 already poses; they now also test persistence
  and `relocation_join` across latitude.

### A5. §5.3 metrics

- **Phase-lock rate:** sign changes of v at the marker per 100 h along tracks ≥ 24 h, with its
  truth value on synthetic scenes. Needs no truth on real data, where it is reported alongside
  c_g.
- **Relocations:** count per 100 track-hours, and the distribution of `hop_km` and Δlat. Needs no
  truth.
- **M2 (temporal subsampling)** is reported for each `relocation_join` setting.

### A6. §10 risks

- New row: *Markers phase-lock to individual ridges and troughs at T21* | Medium–high
  (2026-12-13 probe: 0.4 sign changes per 100 h; median speeds 5–11 m/s) | Smoothing calibrated
  on S01 + S10 in Phase 2 (A3); the G2 bar on c_g (±10%) catches it.
- Row 1 ("Marker tracks drift slowly between adjacent packets"): replace the mitigation "a
  basin-overlap term in the linking cost" with "relocation events (A1), qualified by graph
  adjacency".

## Not proposed

- **Raising `link_r0_km` to cover the hops** (about 2000 km). That loosens the gate everywhere,
  including across waveguides, and decides by distance what the basin decides by topology.
- **The basin centroid as the track position.** A neighbouring lobe still enters the basin with
  its full weight; a crescent's centroid can lie outside it; and C2 basins reach the 14 m/s floor.
- Any change to identification defaults or to the legacy tracker.

## Decisions for Joy

1. Record relocation events in C3 (A1, first part). Low risk: it adds information only.
2. Add the `relocation_join` flag, default `off`, with the benchmark choosing among
   `off` / `basin` / `basin+graph` (A1, A2).
3. Move spatial-smoothing calibration up to Phase 2, before persistence (A3).
4. Add scenario S11b and the S16/S17 assertions (A4), and the two metrics (A5).
5. Choose the identification operating point for `graph_edges`: package default (edge pruning
   3e-5) or `visualize_operating_point.yaml` (0.02). They differ in 1 of the 14 cases. This is
   tied to the open operating-point question of §4.3.
