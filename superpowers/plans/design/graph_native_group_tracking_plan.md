# Design A — Graph-Native Group Tracking (Spine + Amplitude-Profile Center)

> **Status:** full design, 2026-08-13; revised the same day to incorporate
> `group_tracking_design_review.md` (findings A1–A10, C1–C5), then per
> `group_tracking_revision_review.md` (findings R1–R7; that file's §6 records
> four adjustments made while applying its fixes), then a finalization pass the
> same day (F1–F3: the §0.1 decidability check and failure branches, the
> unweighted companion slope in §3.6, and the §3.3 weight-power nomenclature —
> see `group_tracking_finalization_note.md` §5). Option A of
> `group_tracking_options.md`. Recommended option; Design B
> (`union_graph_group_tracking_plan.md`) is the documented fallback, to be built
> only if this design fails the spine gate in §5's failure protocol — and B now
> carries required design work of its own (its §0).
>
> **Implementation is gated on §0.1–§0.2:** the c_g/c_p arithmetic (review C1)
> and the throwaway spine probe (review §6) come before any module code —
> except the one-field `TrackStep.cluster_id` change the probe itself needs
> (§0.2). §0.3 (the holdout) gates acceptance, not code (revision R6).
>
> Supersedes-on-adoption: `envelope_track_hybrid_plan.md` (see §9; edits deferred
> until §0.1 closes — review C5).

## 0. Pre-implementation gates (close before writing module code)

### 0.1 Resolve the c_g vs c_p arithmetic on paper (review C1)

The recorded numbers do not obviously close. The original acceptance target
(309°E → 40°E over Apr 12–17 ≈ 120 h) implies c_g ≈ 0.76°/hr, while the
2026-08-07 assessment records the constituent troughs "each creeping east ~1°/hr"
— i.e. c_g < c_p, inverting the `c_g > c_p` invariant this design leans on
(§3.6). Barotropic Rossby dynamics require c_gx − c_px = 2βk²/(k²+l²)² > 0, so at
least one recorded number is loose. Before any code:

- re-read the 2026-06-19 purple diagnostic and extract the actual ridge timing
  (when the amplitude ridge reaches 40°E, and from where it starts);
- measure c_p properly from the three trough lineages (LS slope, §3.6), not from
  the "~1°/hr" shorthand;
- check magnitudes against the dispersion relation with k taken from the observed
  node spacing.

Output: a short note (an `assessments/` entry) fixing the expected c_g range, its
uncertainty, and its sign relative to c_p. That range is pasted into acceptance
criterion 1. **Joy signs off.** The §9 disposition edits wait for this — three
plans currently point at an invariant whose sign is unverified for the acceptance
case (review C5).

**Which leg binds (revision R5).** Two of the three inputs above are readings
of the same purple case that criterion 1 evaluates, so they cannot be the bar.
Binding: the **dispersion-relation magnitude** (k from observed node spacing,
with stated l assumptions bounding the range) is the c_g range pasted into
criterion 1; the **sign relation** `c_g > c_p` (guaranteed by
`2βk²/(k²+l²)² > 0`) is the hard invariant; the eyeball ridge timing is
recorded as a consistency check that may disagree without failing the run —
disagreement is reported, not fatal. The note also **names the §0.3 holdout**
(a one-line decision; candidates are on disk — §0.3).

**Decidability check — run this arithmetic first (finalization F1).** The three
inputs above are not independent: the dispersion relation ties the c_g − c_p gap
to the node spacing, and at the geometry these plans currently assume, criterion
1 may not be decidable at all. At 45°N (β = 1.62e-11 m⁻¹s⁻¹, 1° lon = 78.6 km,
1 m/s = 0.046°/hr), with **path nodes alternating crest/trough so node spacing is
a *half* wavelength**, λ = 2·Δs — the factor-of-2 trap: taking k = 2π/Δs instead
of 2π/(2Δs) quarters the predicted gap:

| node spacing Δs | λ | zonal wavenumber | c_g − c_p (l = 0) | (l = k/2) | (l = k) |
|---|---|---|---|---|---|
| 8° | 16° | 22 | 0.06°/hr | 0.04°/hr | 0.015°/hr |
| 10° | 20° | 18 | 0.09°/hr | 0.06°/hr | 0.02°/hr |
| 15° | 30° | 12 | 0.21°/hr | 0.13°/hr | 0.05°/hr |
| 20° | 40° | 9 | 0.37°/hr | 0.24°/hr | 0.09°/hr |
| 30° | 60° | 6 | 0.84°/hr | 0.54°/hr | 0.21°/hr |

Two consequences, both settled in the note **before** the acceptance run:

1. **The stated packet geometry and the recorded velocities are mutually
   inconsistent.** A 40–60° packet holding 6–8 alternating nodes gives
   Δs ≈ 5.7–12° (zonal wavenumber 15–31), where the gap is **0.03–0.13°/hr**
   (l = 0) — against the 0.24°/hr implied by the recorded pair (c_g ≈ 0.76 vs
   c_p ≈ 1.0). That is short by a factor of ~2 at the most favourable corner of
   the premise (60° packet, 6 nodes) and ~8 at the least favourable (40°, 8
   nodes), and any nonzero l widens the shortfall. The recorded gap instead
   needs Δs ≈ 16–20°, i.e. the *sparse* end of the node-count premise. At most
   one of {stated packet width, stated node count, recorded c_p, recorded c_g}
   survives; the note says which, with §0.2's measured node-spacing distribution
   as the arbiter.
2. **That inconsistency is a squeeze, and it is the thing to check in the first
   hour.** The geometry that makes criterion 1 *decidable* (Δs ≳ 15°) is the
   geometry that *starves the fit*: with n ≥ 6 nodes, Δs ≥ 15° means a packet
   ≳ 75° wide — well beyond the 40–60° assumed — while at 4–5 nodes the joint fit
   is at or below its dof floor (§3.3: N = 4 alternating falls to centroid). The
   window where both hold is narrow and may be empty. **§0.2's node-spacing and
   packet-width distributions therefore decide §0.1, not just §3.3's degrees of
   freedom** — one measurement, two gates. If the window is empty, say so in the
   note and take the consequence below rather than picking whichever end flatters
   the result.

**Pre-registered response if criterion 1 is undecidable.** Criterion 1's CI test
requires c_g − c_p > ~2·stderr(c_g). Compute the predicted gap from §0.2's Δs,
compare against the slope stderr the probe's center series implies, and record
the verdict *before* acceptance runs. If the gap is below resolution, criterion
1's "CI excludes c_p" leg is **reported as undecidable on this case** and the
design is judged on the remaining legs (continuity, over-connection, fit health)
plus §5 criterion 4's synthetic recovery, where c_g and c_p are prescribed and
the separation is whatever we choose. Undecidable is a stated limitation — neither a
pass nor a failure, and explicitly not grounds for switching to Design B.

**Pre-registered response if the sign inverts.** If measured c_p ≥ predicted
c_g, both measured like-for-like per §3.6, that is **not a bug to debug**:
`2βk²/(k²+l²)² > 0` for every k, l, so a real inversion falsifies a premise, not
the code. Ranked diagnoses, fixed here so they cannot be shopped afterwards:
(a) the trough lineages are not tracking wave phase — check whether lineage
longitudes advance smoothly or jump at handoffs, and look at the lineage c_p
scatter; (b) the window holds more than one packet, making the measured "c_g" a
fictitious speed across two lifecycles — §5's over-connection diagnostics are
the same evidence read for a different purpose; (c) the barotropic model does
not apply (strong meridional shear, non-modal growth), in which case the
`c_g > c_p` invariant is withdrawn *for this case* and the design is judged on
the synthetic suite plus the §0.3 holdout. None of the three is a reason to
reach for Design B — they are premise or case-selection failures, and B inherits
every one of them unchanged.

### 0.2 Spine probe — throwaway script (review A2/A3/A6/A7; revisions R1/R2)

Before module code, one script over the purple window dumping, per spine track:

- spine path lengths, the nodes-per-packet distribution, **and the per-species
  node-count distribution** (revision R1 — the single number that decides
  whether *any* fit family has degrees of freedom, and whether §3.3's joint fit
  suffices or the whole fitted-peak premise needs revisiting; the "4–8 nodes"
  premise is unevidenced and the identification floor is 2 — `rwp_graph.py:544`);
- **the node-spacing and instantaneous packet-width distributions** (finalization
  F1) — the same dump, read for a second purpose: Δs sets the predicted c_g − c_p
  gap through the dispersion relation, so this measurement decides whether
  criterion 1 is decidable *and* whether the fit has degrees of freedom. Report
  Δs and width per timestep, not just their means; the §0.1 note consumes both;
- per-timestep **lineage Jaccard** between consecutive identified paths (the
  membership-churn diagnostic, §3.3 — lineage-keyed per revision R2), plus the
  **lineage-coverage fraction** of path nodes (how many carry a lineage at
  all), which calibrates criterion 1's collapse bar and criterion 2's
  undefined-adjacency bar;
- footprint area and footprint-centroid-jump series (the over-connection
  diagnostic, §5);
- the raw fitted-center series — and the `d_asym` series — from a prototype of
  §3.3's joint fit.

The lineage keying means the probe needs `track_features()` output joined to
graph nodes, so **one module change is permitted before the probe**:
`TrackStep.cluster_id` (§3.4), a backwards-compatible one-field append with its
own tests. Nothing else.

This answers empirically, in an afternoon: does the spine hold (A6), does it
over-connect instead of breaking (A7), how bad is membership churn (A2), and
what n the fit actually sees per species (A3/R1) — before any surface area is
built. It also calibrates the provisional continuity, diverged-fraction, and
undefined-adjacency bars in criteria 1–2.

### 0.3 Name a holdout case (review C4; revision R6)

Both designs currently live or die on one event, and the A→B gate would be
decided on that same event. Name a second RWP event as a holdout: not used
during development, run once at acceptance. Without it, "A failed, switch to B"
is a coin flip on one realization.

Naming is a decision, not a download — suitable candidates are already on disk
(`datasets/souders_v_1.nc`, `souders_v_2.nc`, `event_winds_abs_1.nc`,
`event_winds_abs_2.nc`, `v_winds_300mb_nh_2022_2023.nc`). The holdout is named
in the §0.1 note (before any development results exist, so the choice cannot
be shopped) but **gates acceptance (§8 step 6), not module code** (revision
R6): pure-function work has no dependency on it.

## 1. Summary

Group velocity lives in the amplitude distribution over a packet's extrema, not in the
motion of any extremum. This design adds a thin diagnostic layer on top of two
components that already exist (the spine's fitness for this case is the honest
bet — §7 risk 1):

1. **Identity spine** — the existing RWP-level tracking graph
   (`waper/tracking/tracking_graph.py`): nodes `(time, rwp_id)`, energy-overlap
   edges, `get_track_paths` for track extraction. Unchanged.
2. **Group diagnostic** (new, small) — per spine track, per timestep: order the
   packet's extrema along its identified path, fit one smooth profile to
   (arc-length, amplitude²) **with a crest/trough offset term** (§3.3), take
   the fitted peak as the **packet center**. The center's trajectory is the
   group track; its inverse-variance-weighted zonal LS slope is c_g.
3. **Phase attachment** — the existing feature-track layer
   (`waper/tracking/feature_tracks.py`). Lineages hang off the spine; the center
   crossing from lineage *i* to lineage *j* is a **handoff**, legitimate iff *i* and
   *j* are graph-adjacent along the packet's path.

No Hilbert transform anywhere in the tracker. The Zimin envelope stays a Layer-4
comparison tool only (`scripts/method_comparison/`), unchanged.

## 2. Architecture

```
v(λ,φ,t) ─► identify_rwps() ─► per-timestep: pruned_graph, identified_rwp_paths,
    │                          rwp_info[(path)] = {rwp_id, polygon, …}   (unchanged)
    │
    ├─► track_rwps() ─► _pruned_tracking_graph ─► get_track_paths()
    │                   spine paths: [(t0,rwp), (t1,rwp'), …]            (unchanged)
    │
    ├─► extract_features()/track_features() ─► FeatureTracks (lineages) (one field
    │                                           added to TrackStep, §3.4)
    │
    └─► NEW  waper/tracking/group_track.py
           build_group_tracks(waper, feature_tracks)
                                 : spine path + per-timestep amplitude profile
                                   → GroupTrack (packet-center trajectory,
                                     churn + over-connection diagnostics)
           group_velocity()      : c_g ± stderr (LS slope, §3.6)
           detect_handoffs()     : center vs lineages → Handoff events
```

All new code is read-only post-processing over a completed `identify_rwps()` +
`track_rwps()` + `track_features()` run — the same contract `feature_tracks.py`
follows. **No changes to identification, to the tracking graph, or to
`WaperConfig`.** The new functions take keyword parameters directly (they are
diagnostics, not pipeline stages; promote to config only if a sweep ever needs it).

## 3. Component design

### 3.1 Data model (`waper/tracking/group_track.py`)

```python
@dataclass
class GroupStep:
    time: int              # integer time index (as everywhere else)
    rwp_id: int            # the spine node's packet at this timestep
    lon: float             # packet-center longitude, degrees in [0, 360)
    lat: float             # packet-center latitude, degrees
    s_peak: float          # center position on the profile abscissa. Units are
                           # producer-defined: km of arc length here; Design B
                           # reuses this dataclass with degrees (its §3.3)
    s_peak_stderr: float   # vertex stderr, same units as s_peak: delta-method
                           # for gaussian fits, weighted-mean stderr for
                           # centroid steps (§3.3); NaN for n == 1
    lon_stderr: float      # s_peak_stderr mapped through §3.4's geolocation, deg
    amp_peak: float        # fitted amplitude at the center, m/s (>= 0)
    d_asym: float          # crest/trough offset from the joint fit, log-energy
                           # units (§3.3); NaN when the 3-param branch or a
                           # fallback ran
    n_nodes: int           # extrema in the packet at this timestep
    n_attached: int        # of those, how many carry a feature-track lineage —
                           # the coverage context for jaccard_prev (§3.5)
    fit: str               # "gaussian" | "centroid" | "diverged"  (§3.3)
    carrier: tuple         # pruned-graph node key of the path node nearest s_peak,
                           # e.g. ("min", 4) — used by handoff detection
    jaccard_prev: float    # lineage Jaccard with the previous step's identified
                           # path (membership-churn diagnostic, §3.3/§3.5;
                           # lineage-keyed per revision R2); NaN on the first step
    fp_area: float         # packet footprint polygon area (stereographic m²)
    fp_lon: float          # footprint centroid, degrees — the centroid-jump
    fp_lat: float          #   series for the over-connection check (§5)

@dataclass
class GroupTrack:
    track_id: int          # index of the spine path in get_track_paths() output
    steps: list            # list[GroupStep], time-ordered
```

### 3.2 Amplitude profile along the path

For one timestep's packet (one entry of `tsd.identified_rwp_paths`, node attrs from
`tsd.pruned_graph`):

- **Ordering:** the identified path is already an ordered node sequence. Normalise
  orientation so arc length increases **eastward**: unwrap the node longitudes with
  the shortest-arc rule (`((dlon + 180) % 360) - 180`, cumulative); if the unwrapped
  sequence is net-westward, reverse the path first. (Pandey paths are built
  west→east, but normalising is cheaper than assuming.)
- **Abscissa:** `s[i]` = cumulative haversine distance (km, existing
  `waper.identification.utils.haversine_distance`) along consecutive node coords,
  `s[0] = 0`.
- **Ordinate:** `w[i] = scalar[i]**2` — energy weighting. (Amplitude `|scalar|`
  weighting was considered; energy sharpens the peak and matches the energy-overlap
  convention of the tracking layer. Not a tunable.)

### 3.3 Peak fit — `fit_amplitude_peak(s, w, species) -> PeakFit`

Free function so Design B can reuse it verbatim. `species` is the per-node
`node_type` sequence (`"max"` / `"min"`). Returns
`PeakFit(s_peak, s_peak_stderr, w_peak, d_asym, method)`.

**Joint fit with a species term (review A4, via revision R1).** The association
graph is bipartite (`rwp_graph.py:141`), so path nodes strictly alternate
crest, trough, crest, trough — and ridge/trough amplitude asymmetry is a
finite-amplitude signature that *grows* over the lifecycle, pulling a
species-blind fit's vertex toward the stronger species with a bias that drifts
in time and contaminates the c_g slope directly. The first revision answered by
fitting the species separately and averaging the two vertices; that is
**retired**: with the (correct) per-species `n ≥ 4` guard on an alternating
path, the quadratic branch needed **N ≥ 8 total nodes** while the
identification floor is 2 and the plan's own packet-size premise is 4–8 — so
the "fallback" centroid would have been the de-facto estimator, i.e. the exact
mechanism `group_tracking_options.md` §2 blames for the historical zigzag
(revision R1). The asymmetry is one extra *parameter*, not a halved sample:

```
log w_i  =  a·s_i²  +  b·s_i  +  c  +  d·χ_i        χ_i = 1 crest, 0 trough
```

linear in `(a, b, c, d)`, solved by weighted least squares with weights `w_i`
(so the log cannot let the tails dominate — the choice A3 established;
`w = scalar² > 0` always at a surviving extremum, so the log is safe). This *is*
the weighted log-quadratic (Gaussian) fit that A3 established is plain linear
least squares. The weight power is **fixed**, not a tunable; if the synthetic
variants (§5 criterion 4 a–d) fail to recover c_g, the recorded alternative is
`w_i²` (the standard Guo linearisation), adopted through a decision note, not a
sweep.

**What the weight power means (finalization F3).** `w_i = scalar²` is the
*energy*; earlier drafts called the `w_i` power "amplitude weighting", which is
loose — `|scalar|` is the amplitude. More usefully: on a log-transformed ordinate
the correct weight follows from the noise model. Additive noise on `w` gives
`Var(log w_i) ≈ σ²/w_i²`, hence weight `w_i²` (the Guo linearisation);
purely multiplicative noise gives constant `Var(log w_i)`, hence *unweighted*
OLS. The default `w_i` sits deliberately between the two — the honest position
while the noise model is unknown, but a compromise rather than a derived optimum.
If variants 4a–4d show a vertex bias that tracks profile asymmetry, the bracket
to explore is `w_i^p`, p ∈ {0, 1, 2}, adopted via decision note (§4).

- **Primary ("gaussian"):** fit `(a, b, c, d)` when both species have ≥ 2
  nodes and `n >= 5` (4 parameters, ≥ 1 residual dof — vs 1 dof per species at
  N = 8 under the split scheme). When one species has < 2 nodes — impossible on
  an alternating path of ≥ 4 nodes, but reachable for Design B's component
  slices — drop the `d` term (3 parameters, `n >= 4`, `d_asym = NaN`). Vertex
  `s_peak = −b/(2a)`; valid iff `a < 0` and `s[0] <= s_peak <= s[-1]`.
- **Vertex uncertainty (revision R1):** `s_peak_stderr` by the delta method
  through `−b/(2a)` (gradient `[b/(2a²), −1/(2a)]` against the WLS covariance
  of `(a, b)`). **Self-consistency:** if `2·s_peak_stderr` exceeds the mean
  inter-node spacing, the profile is not envelope-like at that step — return
  the centroid position but mark `method="diverged"` rather than report a
  confident number. (Replaces the first revision's species-vertex divergence
  bound, which was ≈ one full inter-node spacing — loose — and required two
  independent fits to exist.)
- **`d_asym`** is the crest/trough asymmetry itself, in log-energy units,
  reported per step. Its monotonic growth over the lifecycle is the
  finite-amplitude signature A4 worried about — now measured instead of merely
  defended against.
- **Amplitude at the center:** `w_peak = exp(a·s_peak² + b·s_peak + c + d/2)`
  — the fitted envelope at the vertex, evaluated at the species midpoint
  χ = ½ (the geometric mean of the two species' envelopes), with no dependence
  on which node happens to sit nearest the center (revision R7). The
  3-parameter branch drops the `d/2`. Reported amplitude is
  `amp_peak = sqrt(w_peak)`.
- **Fallback ("centroid"):** whenever the gaussian branch is invalid or `n` is
  below its floor: `s_peak = Σ s·w / Σ w`, `w_peak = np.interp(s_peak, s, w)`,
  `s_peak_stderr = sqrt(Σ w·(s − s_peak)² / Σ w) / sqrt(n_eff)` with
  `n_eff = (Σw)² / Σw²` — the weighted-mean standard error; conservative, but
  it keeps the step usable by §3.6's weighted slope (revision R4 needs every
  step to carry a variance). For `n == 1`: `s_peak = s[0]`, `w_peak = w[0]`,
  `s_peak_stderr = NaN`.
- **"diverged"** steps carry the centroid position and its stderr but are
  excluded from the velocity fit (§3.6) and counted against criterion 1's
  diverged-fraction bar.

**What this layer does and does not remove (review A2; re-keyed per revision
R2).** There is no raster threshold in this computation. But packet
*membership* is decided upstream by identification, and that decision churns by
construction: path selection is greedy and node-disjoint
(`rwp_graph.py:461-471`), and `reassign_orphans` truncates a host path at the
splice point (`rwp_graph.py:519-537`) — the codebase itself states that the RWP
group's "membership flips between timesteps" (`feature_tracks.py:3-5`). The
historical zigzag mechanism is therefore **relocated, not eliminated**: nodes
still enter and leave the profile discretely between timesteps, via path
membership instead of a raster threshold. The design's answer is to *measure*
that churn rather than hide it: a per-timestep **lineage Jaccard** between
consecutive identified paths — each path's node set mapped to feature-track
lineage ids via `lineage_map` (§3.7), unattached nodes counted as distinct
singletons so they register as churn rather than vanish — is computed alongside
the center (§3.5) and reported with every center series (acceptance §5). The
first revision keyed this comparison by `(node_type, cluster_id)` **across**
timesteps; cluster ids are re-drawn from scratch every timestep
(`topology.py:225-261`), so that comparison was a no-op returning
plausible-looking numbers (revision R2). Lineages — footprint-IoU feature
tracks — are the only cross-timestep node correspondence in the codebase.
Caveat, measured rather than assumed: the singleton rule makes `jaccard_prev`
conflate membership churn with lineage-coverage gaps, so `n_attached` (§3.1) is
carried per step and the §0.2 probe records the coverage fraction before
criterion 1's collapse bar is frozen. Residual wobble in the center itself is
handled in §3.6, on the 1-D series, never on the field.

### 3.4 Center geolocation and the carrier node

- Linearly interpolate (unwrapped-lon, lat) vs `s` at `s_peak`; re-wrap lon into
  `[0, 360)`. Single-node packets use the node's own coords. `lon_stderr` =
  half the unwrapped-lon width of the image of `s_peak ± s_peak_stderr` under
  the same interpolation (a locally meridional path thus correctly yields a
  small center-*longitude* uncertainty); NaN where `s_peak_stderr` is NaN.
- `carrier` = the path node whose `s[i]` is nearest `s_peak` (ties → higher `w`).
- **`TrackStep` gains one field** (`waper/tracking/feature_tracks.py`):
  `cluster_id: int = -1`, populated in `_step()` from `feature.cluster_id`.
  This is the join key between lineages and graph nodes: a pruned-graph node is
  identified within a timestep by `(node_type, cluster_id)` (one node per cluster per
  type — see `rwp_graph.compute_association_graph`). Backwards-compatible dataclass
  append; `feature_tracks_to_dataframe` gains the column.

### 3.5 Track assembly — `build_group_tracks(waper, feature_tracks) -> list[GroupTrack]`

Requires `identify_rwps()`, `track_rwps()` and `track_features()` to have run.
The feature tracks are an **explicit argument** (revision R2): lineages are the
only cross-timestep node correspondence in the codebase, this function's
diagnostics consume them, and reaching into `waper` internals would hide the
dependency. §2's architecture already runs `track_features()`.

1. `spine_paths = get_track_paths(waper._pruned_tracking_graph)` — the existing
   greedy independent longest-weight paths. Merge/split structure stays
   inspectable in the raw `_tracking_graph`; this design does not consume it —
   **and that is a tension to own, not hide (review A9):** downstream development
   physically involves packet mergers, while the spine is merge-free by
   construction. A merger the spine walks through surfaces as a non-adjacent
   handoff (§3.7) or an over-connection flag (§5); both route the analyst to the
   raw `_tracking_graph` in/out-degrees, and that inspection is part of the
   acceptance workup, not optional.
2. For each spine path, for each `(time, rwp_id)` node: find the identified path via
   `tsd.rwp_info` (the entry whose `["rwp_id"] == rwp_id`; key is `tuple(path)`),
   compute §3.2–3.4, append a `GroupStep`. Per step also compute the diagnostics:
   `jaccard_prev` = **lineage Jaccard** between this step's identified path and
   the previous step's — each path's nodes mapped through
   `lineage_map(feature_tracks)` (§3.7), unattached nodes counted as distinct
   singletons (churn, not silence); `n_attached` = the count of this step's
   path nodes that resolved to a lineage; `fp_area`, `fp_lon`, `fp_lat` from
   the `rwp_info` polygon (inverse-stereographic for the centroid in degrees).
   Cluster ids are never compared across timesteps — they are re-drawn from
   scratch every timestep (`topology.py:225-261`; revision R2).
3. A spine node whose `rwp_info` entry is missing (cannot happen today — tracking
   nodes are built from `rwp_info` — but guard anyway) is skipped with a
   `logger.warning`, not fabricated.

### 3.6 Velocity — least-squares slope with a standard error (review A5)

The existing `phase_velocity` telescopes to a function of its two endpoints alone
(`feature_tracks.py:227-237`): intermediate steps cancel, endpoint noise passes
through at unity gain, and the endpoints are exactly where node counts are
smallest and membership least settled. The earlier draft's "endpoint-dominated,
so smoothing would not change it materially" rationale was backwards and is
retired. That formula is **not** reused here.

- `ls_zonal_speed(times, lons, dt_hours) -> (speed, stderr)` — unwrap the
  longitude series (shortest-arc, cumulative), least-squares slope of unwrapped
  lon vs time over **all** steps, standard error from the fit residuals.
  `(nan, nan)` for < 2 steps; `stderr = nan` for exactly 2.
- `group_velocity(track, dt_hours)` — **inverse-variance-weighted** LS slope
  over `GroupStep.lon` (revision R4): weights `1 / (lon_stderr² + δ²)` with
  `δ` = the dataset's longitudinal grid spacing (regularises near-zero
  stderrs; fixed, not a tunable; NaN `lon_stderr` — single-node steps — enters
  as 0, i.e. weight `1/δ²`). Steps with `fit == "diverged"` are
  **excluded** from the fit and their fraction reported next to the estimate;
  the slope stderr comes from the weighted fit. The `fit` label thereby
  changes the reported number instead of riding along as an unread column.
- **Both estimates are always returned (finalization F2).** `group_velocity`
  yields `(c_g_weighted, stderr_weighted, c_g_unweighted, stderr_unweighted)` —
  the second pair being the plain unweighted LS slope over the *same*
  non-diverged steps. Reason: the two stderrs feeding the weights are not the
  same kind of quantity. A `"gaussian"` step's is a *fit* uncertainty (delta
  method); a `"centroid"` step's is a *packet-width*/√n_eff spread — larger by a
  factor of a few, and larger in the same direction as the fit-method label.
  Since fit method correlates with node count and lifecycle phase, and the
  `"diverged"` exclusion is likewise non-random (weak-curvature steps —
  under-sampled or broad profiles — are preferentially dropped), both the
  weighting and the censoring can tilt the slope in a lifecycle-correlated way.
  Two estimates that agree within their stderrs mean neither is doing the work;
  a material disagreement means the weighting is, which is a finding to report
  and disposition (§5 criterion 1), not to average away.
- **Like-for-like c_p:** the c_g vs c_p comparison uses `ls_zonal_speed` on the
  lineage step longitudes too — the same estimator on both series is what makes
  the `c_g > c_p` invariant a like-for-like comparison. The endpoint
  `phase_velocity` in `feature_tracks.py` is left untouched (existing consumers),
  but this layer's reported c_p comes from the LS estimator.
- `smoothed_center_lons(track, window_hours, dt_hours) -> np.ndarray` — centered
  rolling mean on the **unwrapped** center-longitude series, re-wrapped on
  return; window default **6 h**, min_periods=1. **Plotting only.** Velocities
  are always estimated from the raw series; with an all-steps LS slope, the
  plotted track and the reported slope are now consistent (the old
  smoothed-track/endpoint-slope mismatch is gone).

### 3.7 Handoff detection

```python
@dataclass
class Handoff:
    time: int                    # timestep at which the new carrier takes over
    from_track: int              # FeatureTrack.track_id of the previous carrier's lineage
    to_track: int                # lineage of the new carrier (-1 if carrier has no lineage)
    graph_adjacent: bool | None  # linked along a packet path? None = undefined:
                                 # no lineage spans both timesteps (revision R2)

def lineage_map(feature_tracks) -> dict      # (time, node_type, cluster_id) -> track_id
def path_adjacency(waper, lineage_of)        # -> is_adjacent(prev_key, curr_key, t) -> bool | None
def detect_handoffs(group_track, lineage_of, is_adjacent) -> list  # list[Handoff]
```

The adjacency test is a callable so Design B can reuse `detect_handoffs` verbatim
with its own graph-edge check.

- `lineage_map` builds `lineage_of[(time, node_type, cluster_id)] -> track_id` from
  the feature tracks (first-claim wins on the rare duplicate; log it). The key
  is **within-timestep only** — sound, because identification keeps one graph
  node per cluster per type per timestep. It is never used to equate nodes
  across timesteps: cluster ids are re-drawn from scratch every timestep
  (`topology.py:225-261`), so a cross-timestep `(node_type, cluster_id)`
  comparison is a no-op that returns plausible-looking numbers — the first
  revision made exactly that mistake, twice (revision R2).
- Walk consecutive `GroupStep` pairs. A handoff is emitted when the carrier's
  *lineage* changes (same lineage, different node ⇒ not a handoff; carrier without a
  lineage ⇒ `to_track/from_track = -1`, still emitted — an unattached carrier is
  reportable, not an error).
- `graph_adjacent` = `is_adjacent(carrier_prev, carrier_curr, t)`, computed
  **inside a single timestep's graph**, where the node key is valid (revision
  R2): resolve `carrier_prev` (a t−1 key) to its lineage, take that lineage's
  node **at time t** — which has its own time-t `(node_type, cluster_id)` —
  and test whether it and `carrier_curr` are consecutive along one identified
  RWP path at time t (the pruned association graph's surviving anatomy — this
  is "energy flux flows along the waveguide" made checkable). Symmetric
  fallback at t−1 via `carrier_curr`'s lineage. If **neither** lineage spans
  both timesteps, adjacency is `None` — undefined, a third state reported as
  such and never coerced to `False`, or criterion 2's rate silently penalises
  lineage death.
- Handoffs with `graph_adjacent=False` are **flagged, never suppressed**: they are
  the audit trail for spine misassignments *and* for physical mergers the
  merge-free spine cannot express (§3.5, review A9). A carrier that skips a node
  because the intervening node has no lineage is physically unremarkable but
  mechanically non-adjacent — which is why acceptance treats adjacency as a
  rate over the *defined* handoffs, with the undefined fraction bounded
  separately (review A8; revision R2).

### 3.8 IO surface (`waper/io/extract.py`)

- `extract_group_tracks(waper, tracks) -> pd.DataFrame` — columns `track_id, time,
  rwp_id, lon, lat, s_peak, s_peak_stderr, lon_stderr, amp_peak, d_asym,
  n_nodes, n_attached, fit, carrier_node_id, jaccard_prev, fp_area, fp_lon,
  fp_lat` (carrier serialised with the existing `_serialize_node_id`).
- `extract_handoffs(handoffs_by_track) -> pd.DataFrame` — columns `track_id, time,
  from_track, to_track, graph_adjacent` — the last serialised as
  `{"true", "false", "undefined"}` so the tri-state survives into the frame
  (revision R2).
- `feature_tracks_to_dataframe` gains `cluster_id` (§3.4).

No catalogue-schema change is required for acceptance; wiring the two frames into
`waper/io/catalogue.py` follows the existing extract-function pattern and may ride
along if trivial.

## 4. Parameters

| Parameter | Default | Where | Note |
|---|---|---|---|
| spine pruning | `track_pruning_threshold=8000` km, `track_weight_threshold=None` | existing `WaperConfig` | unchanged; the spine bet is taken at current defaults first. NB: 8000 km ≈ 101° lon per hourly step at 45°N — the gate is effectively inert, which is why §5's over-connection checks exist (review A7) |
| profile weighting | energy (`scalar²`) | fixed | not a tunable (§3.2) |
| fit family | joint weighted log-quadratic (Gaussian) with species offset term; centroid fallback | fixed | the first revision's split-and-average is retired: per-species `n ≥ 4` on a bipartite path needs N ≥ 8 while the floor is 2, making the centroid the de-facto estimator (revision R1). Weight power `w_i` is fixed; `w_i²` (Guo linearisation) is the recorded alternative if the synthetic variants fail, adopted via decision note, not sweep |
| vertex-CI divergence bound | 2·s_peak_stderr > mean inter-node spacing | fixed | §3.3 self-consistency check (review A4 via revision R1 — replaces the species-vertex disagreement bound, which was ≈ one full node spacing, loose) |
| velocity weighting | 1/(lon_stderr² + δ²), δ = lon grid spacing | fixed | §3.6 (revision R4); `"diverged"` steps excluded from the slope. The unweighted slope over the same steps is returned alongside and reported with it — the weighting mixes fit-uncertainty and packet-width stderrs, so the pair is the check that the weights are not driving the answer (finalization F2) |
| `window_hours` | 6 | `smoothed_center_lons` arg | plotting only |
| handoff adjacency | path-consecutive at t-1 or t | fixed | 1-hop; widen only with evidence |

Deliberately **no new `WaperConfig` fields** — the layer has nothing to tune during
identification/tracking. That also means the diagnostic is a functional of
identification's node set, which *is* tunable — hence the §5 sensitivity
criterion (review C3).

## 5. Acceptance criteria

On `forecast_bust_hourly.nc` (coarsened 4×, `lon % 360`-sorted — see
`project_feature_tracks` perf note) with the working operating point
(GT=0.02 / penalty=4000 / ST=20, per `visualize.py`). The analysis window is
**Apr 12–18** (`scripts/diag_purple.py:28`) — earlier drafts and
`group_tracking_options.md` §4 named Apr 11, a date the diagnostic cannot produce
(review A1).

1. **Purple case (the reason this exists, `slow` test).** One spine track
   continuous from the Atlantic sector (~300–320°E) at the window start, for
   which **all** of the following hold — a rate with an uncertainty, not a finish
   line (review A1/A7):
   - **Rate:** `group_velocity` (inverse-variance-weighted LS slope ± stderr,
     §3.6) lies in the expected c_g range fixed by §0.1 (the
     dispersion-relation leg binds — §0.1/revision R5), with the sign relation
     to c_p that §0.1 established, and its 95% CI excludes the LS c_p of the
     attached trough lineages. **Unless §0.1 recorded the CI leg as
     undecidable** (predicted c_g − c_p below ~2·stderr at the measured node
     spacing — finalization F1), in which case that leg is reported as
     undecidable and the remaining bullets carry the criterion.
   - **Weighted vs unweighted (finalization F2):** both slopes from §3.6 are
     reported. Agreement within their stderrs is the expected result; a material
     disagreement means the inverse-variance weights (which mix fit-uncertainty
     and packet-width stderrs across fit methods that correlate with lifecycle
     phase) are driving the estimate, and must be dispositioned in the
     assessment entry before the number is quoted anywhere else.
   - **Fit health (revision R4):** the fraction of steps by `fit` method is
     reported; the `"diverged"` share stays under a bar frozen from the §0.2
     probe (provisional: ≤ 20%), and the excluded diverged steps are listed
     with the estimate — a CI that only excludes c_p because inconvenient
     steps were dropped is not a pass.
   - **Continuity:** the raw center series is continuous. Provisional bar:
     95th-percentile per-step |Δcenter| ≤ 3° and no single step > 8°; the §0.2
     probe calibrates and freezes the final numbers before the acceptance run.
   - **Over-connection check:** the per-step lineage Jaccard (§3.3/§3.5, with
     `n_attached` for context), footprint-area, and footprint-centroid-jump
     series are reported alongside the center series. Sustained Jaccard
     collapse (< 0.2 for more than 6 consecutive hours; bar calibrated against
     the §0.2 probe's lineage-coverage fraction) or a footprint-centroid jump
     exceeding the packet's own footprint scale flags the spine as having
     walked across distinct packets; every flagged step must be explained in
     the assessment entry — a collapse driven by lineage-coverage gaps is
     dispositioned as coverage, not welding. A center that
     marches east while these flags fire is a **failure**, not a pass.
2. **Lineage attachment (a rate, not a binary — review A8; tri-state per
   revision R2).** ≥ 3 distinct trough lineages attach to the track over its
   life; of the handoffs whose adjacency is **defined**, ≥ 80% have
   `graph_adjacent=True`; the **undefined** fraction (no lineage spans the two
   timesteps — §3.7) is reported and stays under a bar frozen from the §0.2
   probe's lineage-coverage number (provisional: ≤ 30%) — without this bar,
   lineage death could make the 80% rate vacuous; and every non-adjacent and
   every undefined handoff is individually inspected (raw `_tracking_graph`
   in/out-degrees at that step — mergers are physical, review A9) and
   dispositioned in the assessment entry.
3. **No expressiveness regression:** phase tracks still terminate at the purple
   seed's physical decay (t = 11). That behaviour was correct; it must not change.
4. **Synthetic (fast unit, toughened — review C2).** The constant-shape packet
   `v(λ, t) = A(λ − c_g·t) · cos(k·(λ − c_p·t))` with prescribed `c_g ≠ c_p`
   (e.g. c_g = 2·c_p; benchmark grid, amplitude 30 — see `results/benchmarks.md`
   for why not 20) is the **base case only** — every bias in reviews A3/A4 is
   zero in it by construction. Add variants, assert `group_velocity` ≈ c_g and
   lineage `ls_zonal_speed` ≈ c_p within 20% on each, and record the bias sign:
   - (a) growing amplitude, `A(·)·exp(γt)` (lifecycle growth);
   - (b) asymmetric envelope (skewed A, leading edge steeper);
   - (c) unequal crest/trough amplitudes (finite-amplitude asymmetry) — the
     joint fit must also recover the imposed offset `d_asym` with the right
     sign (revision R1);
   - (d) node birth/death at the leading edge (envelope wide enough that extrema
     enter/leave the identified path during the run).
5. **Sensitivity (review C3).** The purple c_g is not a result until shown
   stable: re-run under `lat_gate` ∈ {10, 15, 20} (never swept — 2026-08-07
   assessment) × GT ∈ {0.0, 0.01, 0.02}; the c_g estimates must agree within
   their standard errors. Instability is reported as instability, not averaged
   away.
6. Existing suite stays green (`pytest -m "not slow"`).

**Failure protocol (numerical criterion, named decider — review C4/A7):** the
spine has **failed** iff no single spine track spans from the Atlantic-sector
start to the window end while passing criterion 1's continuity and
over-connection checks. A broken spine and an over-connected spine that walks
across packets both count — they are the same bet failing in opposite
directions. The failure is recorded in `assessments/` with the §3.5 diagnostics
attached; **Joy decides** the switch to Design B; B is then held to these same
amended criteria on both the purple case and the §0.3 holdout. A *center*
misbehaving while the spine passes its checks is a §3.3 bug — debug, don't
switch.

## 6. Testing strategy

New `tests/test_group_track.py`:

- `fit_amplitude_peak`: exact recovery of `(s_peak, d_asym)` on a sampled
  Gaussian-times-species-offset profile; species-offset regression —
  alternating crest/trough amplitudes with a known offset bias a species-blind
  fit but not the joint fit (review A4 / revision R1); `"diverged"` on a
  two-peaked profile (via the vertex-CI bound); N = 4 alternating → centroid,
  N = 5 → gaussian (the dof floor); a species-imbalanced node set with one
  species < 2 nodes takes the 3-parameter branch (Design B's component
  slices); upward curvature and out-of-range vertices → centroid; n ∈ {1, 2};
  `s_peak_stderr` finite, shrinking to 0 as noise vanishes, NaN only where
  specified; returned `method` values.
- `ls_zonal_speed`: exact slope on a linear series; stderr from residuals;
  wraparound (eastward across 0°/360° positive); a fixture with noisy endpoints
  showing the LS slope is stable where the endpoint formula is not (review A5);
  the weighted variant recovers the true slope when one step carries a large
  `lon_stderr` that an unweighted fit would let dominate, and excludes
  `"diverged"` steps (revision R4); `group_velocity` returns four values, the
  weighted and unweighted slopes coincide on a fixture with uniform
  `lon_stderr`, and they diverge on a fixture where large-stderr steps sit at
  one end of the track (finalization F2).
- Center geolocation: path straddling lon 0°/360° (unwrap + rewrap); single-node
  packet; westward-ordered path gets normalised.
- Diagnostics: `jaccard_prev` on hand-built consecutive paths with a fixture
  lineage map (same lineages → 1, disjoint lineages → 0, unattached nodes
  count as distinct singletons, first step NaN — revision R2); `n_attached`
  populated; `fp_area`/`fp_lon`/`fp_lat` populated from a fixture polygon.
- `detect_handoffs`: synthetic three-lineage succession — handoff emitted at the
  right step, adjacency true for path-consecutive carriers (resolved through
  lineages into a single timestep's graph — revision R2), false for a contrived
  non-adjacent jump, **undefined (`None`)** when neither carrier's lineage
  spans both timesteps, unattached carrier → `-1`.
- `TrackStep.cluster_id`: default `-1`, populated from `Feature`, in the dataframe.
- Acceptance 4 (base + variants a–d) as fast integration tests; acceptance 1–3
  and 5 as `slow` tests.
- Science-facing: record the §0.2 probe and the first forecast-bust run in
  `datasets/experiments/` and `assessments/` entries, per existing conventions.

## 7. Risks

1. **The spine bet (the honest risk — evidence stated fairly, review A6).**
   Footprint/energy overlap must hold packet identity through trough succession —
   new leading-edge troughs must be born *inside* the moving footprint so the
   `(t, rwp) → (t+1, rwp')` edge survives pruning. The 2026-08-07 assessment's
   "the RWP-level tracker works" is that file's one **unsourced** sentence (no
   Wins bullet, no citation), so it is not evidence for this bet. The one
   relevant measurement cuts the other way: `results/method_comparison_sweep.csv`
   records Zimin-only area **0.29** vs WAPER-only **0.04** — WAPER footprints are
   close to strict subsets of the envelope, i.e. truncated relative to true
   packet extent, and the truncation lives exactly at the leading edge where the
   bet needs new troughs to be born inside the footprint. Mitigation: the §0.2
   probe tests the bet empirically before any module code; the fallback (Design
   B) exists but carries its own required design work (its §0). Do **not**
   respond to a spine break by loosening `track_pruning_threshold` past 8000 km
   without recording why.
2. **Over-connection is the likelier failure mode (review A7).** At 45°N the
   8000 km distance gate is ≈ 101° of longitude per hourly step — inert — so the
   spine is effectively "any nonzero energy overlap", and `get_track_paths`
   maximises **summed** edge weight (`tracking_graph.py:167-176`), which rewards
   path length. The realistic failure is not a spine that breaks but one that
   never breaks: a greedy walk chaining across distinct packets, producing a
   center that marches east convincingly. Criterion 1's continuity and
   over-connection checks and criterion 2's adjacency rate are the detectors;
   the failure protocol counts a walking spine as a spine failure.
3. **`get_track_paths` greediness at merge/split knots.** The greedy
   independent-path selection could split one physical packet into two spine
   tracks. If seen in the purple case: inspect the raw graph first; the fix (if
   needed) is Design B's component view, not a new heuristic here.
4. **Fit bias drifts with the phenomenon being measured (review A3/A4).** A
   global parabola is fit by the tails, not the peak, and both envelope asymmetry
   (downstream development *is* systematic leading-edge growth) and crest/trough
   asymmetry grow monotonically over the lifecycle — so the vertex bias drifts
   in time and contaminates the slope additively. "Smooth in time" is not a
   defence for a slope estimator. This is why §3.3 carries the species offset
   term (measuring the asymmetry as `d_asym` instead of merely defending
   against it — revision R1), why the vertex-CI divergence flag exists, and why
   synthetic variants 4b/4c must pass before the purple number is trusted.
5. **Lineage join key.** `(time, node_type, cluster_id)` assumes one graph node per
   cluster per type per timestep — true today (`compute_association_graph` keeps one
   representative extremum per cluster). A future identification change breaking
   this shows up as duplicate keys in `lineage_of`; hence the logged first-claim
   rule rather than silent overwrite.
6. **The resolution/conditioning squeeze (finalization F1) — the risk that can
   cost the most time.** The c_g − c_p gap scales as ~1/k² for l → 0, so it is
   set by the node spacing the data actually shows. Wide spacing (few nodes)
   makes the gap resolvable but starves the 4-parameter fit; tight spacing (many
   nodes) conditions the fit well but shrinks the gap below the slope stderr.
   The plans' stated geometry (40–60° packet, 4–8 nodes) sits on the *unresolvable*
   side by an order of magnitude. This is not a code risk and no amount of
   implementation quality touches it — which is exactly why §0.2 measures Δs in
   the first hour and §0.1 pre-registers the undecidable branch. Guard against
   the tempting response: widening the analysis window to lengthen the baseline
   shrinks stderr but does not change the predicted gap, and buys the
   over-connection risk (risk 2) in exchange.

## 8. Implementation order (review A10 — the bet is probed before the surface is built)

0. **§0 gates, in four beats** — F1 splits §0.1, because its decidability
   verdict consumes a number the probe produces:
   1. **§0.1 on paper:** the dispersion arithmetic, the k = 2π/(2Δs)
      convention, the holdout naming (§0.3), and both pre-registered failure
      branches — all written *before* any measurement, which is the point of
      pre-registration. The c_g range is left parameterised by Δs, not yet
      frozen.
   2. `TrackStep.cluster_id` + dataframe column + tests — the one permitted
      pre-probe module change, because §0.2's lineage-keyed diagnostics need
      the join key (isolated, backwards-compatible).
   3. **§0.2 spine probe** — including the node-spacing and packet-width
      distributions (F1).
   4. **§0.1 closed:** substitute the measured Δs, freeze the c_g range into
      criterion 1, and record the decidability verdict (and, if it applies,
      which branch fires). **Joy signs off here**, on numbers rather than on
      the parameterised form.

   No other module code before these four. §0.3 gates step 6, not this step
   (revision R6).
1. `fit_amplitude_peak` (joint species-term fit) + `ls_zonal_speed` (incl. the
   weighted variant) + geolocation helpers + tests (pure functions, no Waper
   needed).
2. `lineage_map` + `GroupStep`/`GroupTrack`, `build_group_tracks` (incl. §3.5
   lineage-keyed diagnostics — `lineage_map` moves up from the old step 5
   because the diagnostics consume it, revision R2), `group_velocity`,
   `smoothed_center_lons` + synthetic acceptance test 4 (all variants).
3. **Purple spine run — the gate.** Acceptance criterion 1 evaluated with a
   throwaway driver. On failure, stop here per the failure protocol, with no
   handoff/IO surface built.
4. `path_adjacency`, `detect_handoffs` + tests.
5. `extract_group_tracks` / `extract_handoffs` + tests.
6. Full acceptance (1–3, 5, incl. the §0.3 holdout run) + sensitivity runs;
   experiment + assessment entries.
7. §9 disposition edits (docs only; gated on §0.1 — review C5).

## 9. Disposition of existing docs and plans (on adoption)

**Do not make these edits until §0.1 closes (review C5):** three plans currently
point at a `c_g > c_p` invariant whose sign is unverified for the acceptance
case.

- **`envelope_track_hybrid_plan.md`** — superseded; add a status header pointing
  here. Its §7 disposition table survives with one substitution: everywhere it says
  "envelope tracks", the validation and WD plan amendments now read "spine group
  tracks" (`validation_strategy_plan.md` Layer 1/2; `western_disturbance_validation_plan.md`
  §5.2/§5.4; `regime_rwp_structure_plan.md` embeddedness reuse). The §2.1 Zimin
  promotion into `waper/identification/envelope.py` is **dropped** — `masks.py`
  stays a Layer-4 comparison script.
- **"Group-velocity question"** (needs-Joy register; 2026-08-07 assessment Next #3)
  — resolved by this design; strike on approval.
- **`envelope_segmentation_proposal` simplified variant** — still gated on the
  `lat_gate` sweep, exactly as before; nothing here changes that.
- **`group_tracking_options.md`** — stays as the decision record; this file and
  Design B are its §3 written out (with the review's corrections noted in its
  header).
