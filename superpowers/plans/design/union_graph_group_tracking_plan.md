# Design B — Spatiotemporal Union Graph (Lifecycle Components + Amplitude Ridge)

> **Status:** partial design, 2026-08-13 — revised the same day per
> `group_tracking_design_review.md`. The original header's "no further design
> work" claim is **withdrawn** (review B1/B2): §0 lists two load-bearing pieces
> that are unbuilt *design* work, and both must go back through a decision note
> before implementation. **Do not implement from this document as it stands.**
> Revised again the same day per `group_tracking_revision_review.md`: the §3.2
> tripwire is retuned to within-timestep measures (R3 — fixed in place rather
> than added to §0, because the mechanism is fully specifiable now),
> `max_displacement_deg` is stated (R7), and A's R1/R2 revisions flow through
> the reused primitives (§2). A finalization pass the same day carried A's F1/F2
> through: §3.2's 90° extent bar now carries a calibration warning (it may fire
> on success cases if real packets are as wide as A §0.1's arithmetic implies),
> and §2's reused `group_velocity` returns the unweighted companion slope.
>
> Still **gated**: reach for this only after Design A
> (`graph_native_group_tracking_plan.md`) fails its spine gate under A §5's
> failure protocol (numerical criterion; Joy decides; failure recorded in
> `assessments/`) — noting that A's protocol now counts an *over-connected* spine
> as a spine failure too. If A passes, this document is archived unbuilt. On a
> switch, B is held to A §5's amended acceptance criteria on both the purple case
> and A's §0.3 holdout.
>
> B is strictly more expressive than A (every A diagnostic can be computed on B's
> structure) and does not depend on polygon-overlap identity at all. Its price is
> new machinery, the §0 design debts, and a giant component that is the
> **expected outcome**, not a tail risk (§5).

## 0. Required design work before build (review B1/B2)

This design cannot be implemented from this document alone. Two load-bearing
pieces are missing; both go back through a decision note before any code.

### 0.1 An anti-welding mechanism aimed at the real mechanism (review B1)

The original §5 ladder gates spatial edges and weak–weak temporal matches —
neither of which can weld two packets: within a timestep, paths are node-disjoint
(`rwp_graph.py:461-471`), so spatial edges connect only nodes of one packet. The
dominant welding channel is **membership flipping**: one extremum sits on path A
at time t and on path B at t+1. `reassign_orphans`' path truncation manufactures
this every timestep (`rwp_graph.py:519-537`), and `feature_tracks.py:3-5`
documents it as normal RWP-group behaviour. That extremum's own temporal edge is
a strong–strong, high-IoU match (the purple diagnostic's 0.84–0.94 range) — the
same physical feature — and it fuses two lifecycle components. So the giant
component is the *expected outcome*, and the gates gate edges that were never the
problem.

Time-windowing (old rung 3) bounds the blob for case studies but defines packet
identity by the analysis window — circular — and cannot serve the Layer-2
climatology, which is a stated deliverable of the validation program. **As
written, B has no path to that deliverable.** The required design: a mechanism
that recognises membership flips (e.g. temporal-edge attribution that is aware of
path-identity churn) and/or a ridge-based watershed that splits welded
components. Neither is designed here.

### 0.2 A continuity-constrained ridge estimator (review B2)

See §3.3. The per-timestep unimodal fit originally proposed is not a ridge; the
actual estimator (dynamic programming through the lineage × time plane) is
undesigned.

## 1. Summary

Build one graph over the whole run at the **extremum** level:

- **Nodes** = `(time, node_type, cluster_id)` — one node per identified extremum per
  timestep (the pruned association graph's representatives; one per cluster per type,
  see `rwp_graph.compute_association_graph`).
- **Spatial edges** (within a timestep) = consecutive node pairs along each
  identified RWP path — the waveguide anatomy that survived identification.
- **Temporal edges** (between consecutive timesteps) = footprint-IoU matches from
  the feature layer's own matcher (§3.1, with the collision fix from review B3).

A packet's lifecycle is a **connected component** of this union graph. New
leading-edge troughs join via *spatial* edges even with no temporal parent — which
is exactly how downstream development enters the structure, and exactly what broke
lineage-based identity. The group track is the **amplitude ridge** through the
component — which requires the continuity-constrained estimator of §0.2; the
per-timestep global fit first proposed here is recorded in §3.3 as insufficient.
Lineage slopes give c_p; the ridge slope gives c_g — a *graph Hovmöller*.

## 2. Prerequisites and reuse

Requires a completed `identify_rwps()` run plus the per-timestep feature lists
(`extract_features`). Reuses from Design A's module `waper/tracking/group_track.py`
(built first by the gate, so these exist):

- `fit_amplitude_peak(s, w, species)` — verbatim (A §3.3: joint species-term
  log-quadratic, revision R1; its 3-parameter branch for species-imbalanced
  node sets exists precisely for B's component slices, which unlike A's
  alternating paths may carry unequal species counts).
- `ls_zonal_speed` / `group_velocity` — verbatim (A §3.6:
  inverse-variance-weighted LS slope ± stderr, `"diverged"` steps excluded —
  revision R4; duck-typed over steps with `.lon`, `.lon_stderr`, `.fit` and
  `.time`). `group_velocity` returns the weighted *and* unweighted slopes
  (finalization F2); B reports both for the same reason A does — its component
  slices mix fit methods at least as much as A's paths do.
- `Handoff` dataclass and the adjacency rule (path-consecutive at t−1 or t).
- `TrackStep.cluster_id` (the lineage join key).

It does **not** consume the RWP-level tracking graph, `get_track_paths`, or RWP
footprint polygons — that independence is the point of the fallback.

## 3. Component design (new module `waper/tracking/union_graph.py`)

### 3.1 Graph construction

```python
def build_union_graph(waper, features_by_time,
                      min_temporal_iou: float = 0.10,
                      max_displacement_deg: float | None = None) -> nx.Graph
```

Undirected `nx.Graph`; node key `(time, node_type, cluster_id)`, node attrs
`lon, lat, scalar, rwp_id` (from `tsd.pruned_graph` node attrs + the path's
`rwp_info`). A node lies on exactly one accepted path — path selection is
node-disjoint (`rwp_graph.py:461-471`) and orphan splicing attaches to exactly
one path (`rwp_graph.py:519-537`) — so `rwp_id` is unique per node; **assert**
that rather than guard it (the earlier `shared=True` handling guarded an
impossible state — review B4).

- **Spatial edges:** for every `tsd.identified_rwp_paths` path, add an edge per
  consecutive node pair; attrs `kind="spatial"`, `time=t`, `rwp_id`. Pruned-graph
  edges *not* on any accepted path are excluded — identification rejected them, and
  they are pure giant-component glue.
- **Temporal edges:** for each consecutive timestep pair, strong–strong and
  strong–weak matches only (no weak–weak). Concretely — with the collision fix
  from review B3: first `match_features(strong_t, strong_t+1 + weak_t+1)`; then
  `match_features(weak_t, R)` where `R` is the subset of `strong_t+1` **not
  claimed by the first call** — the same unmatched-heads restriction
  `track_features` uses (`feature_tracks.py:148-151`). Without the restriction a
  `strong_t+1` feature can receive edges from both a `strong_t` and a `weak_t`,
  welding two lineages: `match_features`' one-prev-per-curr guarantee holds only
  *within* a single call (`feature_tracks.py:66-72`). Add an edge per matched
  pair with `kind="temporal"`, `weight=IoU`; **drop matches with IoU <
  `min_temporal_iou`**. Both `match_features` calls pass `max_displacement_deg`
  through (default `None`, matching the feature layer's working runs —
  `feature_tracks_gif.py:61`; stated so the union graph's temporal edges cannot
  silently differ from the feature layer's — revision R7). Feature → node key
  is direct: `(feature.time, feature.node_type, feature.cluster_id)`. Features
  whose key is not a graph node (extremum pruned from all paths) are skipped.

`match_features` returns assignments, not scores, so add a sibling that exposes the
IoU per accepted pair (`matched_pairs_with_iou(prev, curr) -> list[(i, j, iou)]`,
same greedy logic — refactor `match_features` to call it, so there is one matcher).

### 3.2 Lifecycle components

```python
def lifecycle_components(g) -> list[nx.Graph]      # size-sorted subgraph views
def component_stats(g) -> pd.DataFrame             # per component: n_nodes,
                                                   # t_min, t_max, n_timesteps,
                                                   # max_step_lon_extent,
                                                   # n_coexist_steps, node_share
```

`component_stats` is the **giant-component alarm**, retuned twice: per review
B4 (the old `node_share > 0.5` bar would let a component holding 49% of a
season's nodes — already meaningless as "a packet lifecycle" — pass silently),
then per revision R3 — the first retune's total-longitudinal-extent and
time-span triggers fire on the **success** case: a packet propagating
~300–320°E → 40°E sweeps > 120° of total extent precisely when the design
works, and a real lifecycle spans the ~7-day case window. Totals over all
times cannot distinguish "one packet that travelled far" from "two packets
welded"; the distinction lives **within a timestep**. Triggers:

- **always on:** `max_step_lon_extent` — the max over timesteps of the
  within-timestep longitudinal extent of the component's nodes — > 90° (a
  real packet is bounded at any instant, ~40–60° for the purple case, no
  matter how far it propagates); or **coexistence** — at ≥ 2 consecutive
  timesteps the component's same-time nodes fall into ≥ 2 groups separated by
  > 30° of longitude. Two packets coexisting inside one component at the same
  instant *is* welding; propagation never produces it — the sharpest
  available test.

  **Calibration warning (finalization F1).** The 90° bar is anchored to the
  assumed 40–60° packet width, and A §0.1 now records that this width is in
  tension with the recorded c_g − c_p gap: resolving that gap with a
  well-conditioned fit wants packets ≳ 75° wide. If §0.2 measures widths in that
  range, 90° sits close to the signal and this trigger will fire on success
  cases — the same defect revision R3 removed from the total-extent trigger,
  reappearing one level down. **Re-derive the bar from §0.2's measured
  within-timestep width distribution before trusting it**; the coexistence
  trigger, which keys on a gap rather than an extent, is unaffected and is the
  one to lean on if the extent bar has to be loosened.
- **season-scale runs only** (window ≥ 30 days): `node_share > 0.05` or time
  span > 10 days — neither is meaningful on a case window (revision R3).

The always-on bars are provisional until calibrated on the purple run. The
threshold is a diagnostic tripwire, not a behaviour switch — nothing is
auto-pruned.

### 3.3 Group track through a component — **undesigned; see §0.2 (review B2)**

The review is accepted: a single global parabola over a component that may span
several packets at one timestep is neither a ridge nor a packet center, and with
no continuity constraint beyond the unwrap anchor, the center hops whenever the
global amplitude peak swaps between sub-packets — reintroducing the exact zigzag
`group_tracking_options.md` §2 blamed on centroids, now at component scale.
Recovering the ridge picture in the §3.5 export while the estimator stays
unimodal does not rescue this; it concedes the headline mechanism is undesigned.

**Required design (through a decision note, before code):** a
continuity-constrained ridge estimator — dynamic programming / shortest path
through the (lineage × time) plane, seeded from the previous center, with a cost
combining amplitude and step distance. §3.5's Hovmöller table is that
estimator's natural search space, not just an export.

**First attempt, recorded as insufficient** (kept so the decision note can cite
what it replaces): per timestep, sort the component's nodes by anchor-unwrapped
longitude (anchor = previous center, else the amplitude²-weighted circular mean),
apply `fit_amplitude_peak(unwrapped_lon, w, species)` with `w = scalar²`, emit a
`GroupStep` (A's dataclass; `s_peak` carries unwrapped degrees here vs km of arc
length in A). Gap timesteps emit no step. The unimodal-fit-over-a-multimodal-field
and center-hopping defects above are why this does not survive as the design.

### 3.4 Lineages and c_p inside a component

Lineages are *derived from the component*, not imported from `track_features` (whose
seeding/recovery policy is a tracker concern, not a structure concern):

```python
def component_lineages(comp) -> dict[int, list]   # lineage_id -> time-ordered nodes
```

= connected components of the **temporal-edges-only** subgraph of `comp`. A
temporal split keeps both branches in one lineage set, so a lineage can hold two
nodes at the same timestep — and a velocity formula over such a set is undefined
(review B4). **Explicit rule:** for the c_p series, reduce each lineage to one
node per timestep — the max-`|scalar|` one — and record `n_branches` alongside;
the fine-grained split/parent story stays with the feature-track layer. Per
lineage, phase speed = `ls_zonal_speed` (A §3.6) over the reduced node lons.
Handoff detection calls Design A's
`detect_handoffs(group_track, lineage_of, is_adjacent)` unchanged, with
`lineage_of` built from these component lineages and `is_adjacent` a closure over
`comp.has_edge` restricted to `kind="spatial"` edges at t−1 or t.

### 3.5 The graph Hovmöller (export/diagnostic)

```python
def component_hovmoller(comp) -> pd.DataFrame
# columns: time, lineage_id, lon, unwrapped_lon, amp (=|scalar|), is_carrier
```

Long-format table for plotting the (lineage × time) plane: lineage stripes slope at
c_p, the carrier ridge slopes at c_g. This is the design's acceptance-review
artifact for the purple case, and the search space for the §0.2 ridge estimator.

### 3.6 IO surface (`waper/io/extract.py`)

- `extract_union_components(g) -> pd.DataFrame` — node table: `component_id, time,
  node_id` (existing `_serialize_node_id` on `(node_type, cluster_id)`), `lon, lat,
  scalar, rwp_id`.
- Group tracks and handoffs reuse Design A's `extract_group_tracks` /
  `extract_handoffs` unchanged (same dataclasses).

## 4. Parameters

| Parameter | Default | Note |
|---|---|---|
| `min_temporal_iou` | 0.10 | prunes weak temporal glue only. **Cannot prevent welding**: the welding edges are strong–strong and high-IoU (§0.1), so raising it prunes genuine continuity first. Sweep {0.05, 0.10, 0.20} on the purple case before trusting component boundaries |
| weak–weak temporal edges | excluded | fixed; re-admit only with evidence of broken continuity |
| spatial edges | path-consecutive only | fixed (§3.1 rationale) |
| giant-component tripwire | always on: max within-timestep lon extent > 90°, or coexistence (≥ 2 groups > 30° apart at ≥ 2 consecutive steps); season runs only: node_share > 0.05 or span > 10 days | warning only (§3.2, review B4 + revision R3) |
| profile weighting / fit | energy, joint species-term log-quadratic + centroid (A §3.3, revision R1) | inherited from A, fixed — pending the §0.2 estimator design |

No `WaperConfig` changes; same post-processing contract as Design A.

## 5. Giant-component risk — reframed (review B1)

The original mitigation ladder is retained for the record, with its status
corrected: its first two rungs gate edges that were never the welding mechanism
(§0.1), so escalation as written would climb two rungs that cannot help before
reaching the one that only bounds the symptom.

1. ~~Built-in: path-only spatial edges, no weak–weak temporal edges,
   `min_temporal_iou` gate~~ — hygiene worth keeping, but spatial edges cannot
   weld node-disjoint paths and the welding temporal edges are high-IoU; this
   rung does not address welding.
2. ~~Raise `min_temporal_iou` (cheap sweep)~~ — same defect: the welding edges
   sit in the 0.84–0.94 IoU range; any gate high enough to cut them destroys
   genuine continuity first.
3. **Time-windowed analysis** (per event window rather than per season) — bounds
   the blob for case studies, which are the current consumers; but it defines
   packet identity by the analysis window (circular) and cannot serve the
   Layer-2 climatology.
4. **The actual fix is §0.1's design work** — a flip-aware welding mechanism
   and/or a ridge-based watershed that splits welded components at persistent
   amplitude saddles. Not designed here; a decision note comes first, and each
   escalation is recorded in `assessments/`.

## 6. Acceptance criteria

Re-targeted to Design A's **amended** §5 (rate-based, not finish-line), plus
B-specific structure checks. Same dataset/operating point
(forecast_bust_hourly.nc, coarsened 4×, lon %360-sorted; GT=0.02 / penalty=4000 /
ST=20). The analysis window is **Apr 12–18** (`scripts/diag_purple.py:28`; the
earlier "Apr 11" was outside the slice — review A1). These criteria cannot be
finalised until the §0.2 estimator is designed; the structure checks (5) stand
regardless.

1. **Purple case (`slow`):** one lifecycle component spanning the window whose
   ridge (§0.2 estimator) starts in the Atlantic sector (~300–320°E) at the
   window start and satisfies A §5 criterion 1 as amended — LS rate ± stderr in
   the A §0.1 range, CI excluding the lineage c_p, continuity bars, and the
   over-connection diagnostics adapted to components.
2. **≥ 3 lineages** (`component_lineages`) participate; ≥ 80% of carrier handoffs
   are across a spatial edge (`graph_adjacent=True`), non-adjacent ones
   individually dispositioned (rate, not binary — review A8).
3. **Phase behaviour unchanged:** the purple seed's lineage still ends at its
   physical decay (t = 11) — within the component, as a lineage that stops, not as a
   component death.
4. **Synthetic (fast):** Design A's toughened modulated-packet suite (base +
   variants a–d, review C2) built through the union graph — ridge speed ≈ c_g,
   lineage speed ≈ c_p (within 20%).
5. **Structure sanity:** on the purple run, neither **always-on** §3.2 trigger
   (within-timestep extent, coexistence) fires for the component carrying the
   purple lifecycle at `min_temporal_iou=0.10` — the retired total-extent and
   time-span triggers are excluded because they fire on the success case, and
   the node-share trigger is not operative on a case window (revision R3); the
   purple component's node count is stable (±20%) under `min_temporal_iou` ∈
   {0.05, 0.20} — i.e. the answer is not an artifact of the one knob. A
   temporal-edge audit reports the fraction of edges whose endpoints carry
   different `rwp_id`s (the membership-flip channel, §0.1) so welding pressure is
   measured, not assumed away.
6. Existing suite stays green (`pytest -m "not slow"`).

## 7. Testing strategy

New `tests/test_union_graph.py`:

- `matched_pairs_with_iou`: same assignments as `match_features` (regression pin),
  IoU values exposed, `min_temporal_iou` filtering.
- **Collision regression (review B3):** a `strong_t+1` feature claimed in the
  first matcher call receives no second temporal edge from the `weak_t` call.
- `build_union_graph` on a hand-built two-timestep fixture: node keys, spatial edges
  only along paths, weak–weak exclusion, skip of features absent from the graph,
  the `rwp_id`-uniqueness assert.
- `lifecycle_components` / `component_stats`: two disjoint packets → two components;
  each §3.2 trigger fires on its own fixture (within-timestep extent;
  coexistence; the season-only pair on a long-run fixture); and the R3
  regression — a far-travelled single-packet fixture (total extent > 120°,
  span ≈ the window) trips **nothing**.
- Ridge estimator tests: deferred to the §0.2 design note.
- `component_lineages` + handoffs: three-lineage succession fixture (the same one as
  Design A's handoff test, driven through the union graph); branch-reduction rule
  (max-`|scalar|` per timestep) on a split fixture.
- Acceptance 4 fast; 1–3 and 5 as one `slow` test.
- Science-facing: experiment + assessment entries per convention, including the §5
  rung and `component_stats` numbers actually observed.

## 8. Risks

1. **Giant component is the expected outcome, not a tail case** — §0.1/§5. The
   welding mechanism is membership flipping, which identification manufactures
   every timestep; only the undesigned §0.1 work addresses it. Criterion 5's
   temporal-edge audit measures the pressure.
2. **Ridge identity across merges.** When two components touch and merge, the ridge
   jumps. Accepted for case studies (inspectable via the Hovmöller export); a
   climatology consumer needs §0.1 resolved first.
3. **Anchor-based unwrapping** can walk the abscissa origin around the globe over a
   long component. Harmless for a per-timestep fit (only relative lon matters
   within a timestep), but the Hovmöller export must unwrap per component
   consistently — anchor the whole component to its first center. The §0.2
   estimator design must restate this constraint.
4. **Divergence from feature-track lineages.** §3.4 lineages (temporal subgraph)
   will not exactly match `track_features` output (no recovery policy, no split
   spawning). This is intentional; if it confuses downstream analysis, the fix is
   documentation, not merging the two definitions.

## 9. Implementation order (bite-size; full task plan via writing-plans)

Prerequisite: Design A's steps 0–2 (`TrackStep.cluster_id`, `fit_amplitude_peak`,
`lineage_map` and the geolocation helpers) are merged — the gate guarantees this.

0. **Close §0 through a decision note** (anti-welding mechanism + ridge
   estimator). No code before this.
1. `matched_pairs_with_iou` refactor inside `feature_tracks.py` + regression tests
   (incl. the B3 collision pin).
2. `build_union_graph` + fixtures/tests.
3. `lifecycle_components`, `component_stats` + tripwire tests.
4. Ridge estimator per the §0.2 decision note + tests; synthetic acceptance 4.
5. `component_lineages`, handoffs via A's detector + tests.
6. `component_hovmoller` + `extract_union_components`.
7. Purple run → acceptance 1–3, 5; `min_temporal_iou` mini-sweep; experiment +
   assessment entries.

## 10. Disposition notes

- Adopting B (after A's recorded spine failure) inherits Design A's §9 dispositions
  unchanged (envelope plan superseded, Zimin promotion dropped, options note stays
  as the decision record) — including A §9's gate on its §0.1 closing first.
- A's module and tests are **kept** even if the spine is abandoned: `group_track.py`
  provides the fit/velocity/handoff primitives B consumes; only
  `build_group_tracks`' spine dependency goes unused.
- The §0 items and the B3 fix supersede the corresponding Option B text in
  `group_tracking_options.md` §3 (noted in that file's header).
