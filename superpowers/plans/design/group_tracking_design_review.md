# Design Review — Graph-Native (A) and Union-Graph (B) Group Tracking

> **Status:** critical review, 2026-08-13. Reviews
> `graph_native_group_tracking_plan.md` (Design A) and
> `union_graph_group_tracking_plan.md` (Design B), with reference to their decision
> record `group_tracking_options.md`.
>
> **Method:** every load-bearing claim in both documents was checked against the
> current code on `main` (merge commit `7401690`), against
> `results/method_comparison_sweep.csv`, and against the
> [2026-08-07 assessment](../../../assessments/2026-08-07.md). Code facts verified are
> tabulated in §7 with file:line citations. Findings are numbered so they can be cited
> individually when the plans are amended.
>
> **Scope note:** this is a design review, not an identification/tracking performance
> assessment. It contains no new runs and no new figures. §3.6 and §5.1 do bear on the
> `assessments/` record and are flagged there.

## 1. Verdict

The central insight is right and both documents are more confident than the evidence
supports.

Design A is worth building, but three of its load-bearing claims do not survive contact
with the codebase, and its acceptance test is close to unfalsifiable in the pass
direction. Design B has a structural flaw that leaves its headline mechanism
undesigned, a concrete construction bug, and a risk-mitigation ladder aimed at the
wrong failure mode; its header claim of "no further design work" does not hold.

Neither document should be implemented as written. §6 lists the minimum changes.

## 2. What checks out

Recorded because a substantial fraction does, and the corrections below should not be
read as a rejection of the approach.

- **The physical core is correct.** *Group velocity lives in the amplitude distribution
  over a packet's extrema, not in the motion of any extremum.* This is the right
  reframing of the 2026-06-19 purple diagnostic and it is what the feature-track layer
  structurally could not express.
- **The join key is sound.** Association-graph node keys really are
  `("max"|"min", cluster_id)` (`rwp_graph.py:117-118`), one node per cluster per type,
  and `Feature.cluster_id` already exists (`feature_tracks.py:399`). Design A §3.4's
  `TrackStep.cluster_id` addition is trivially correct and backwards-compatible.
- **`rwp_info` retrieval is the established idiom.** Keyed by `tuple(path)` with unique
  per-timestep `rwp_id = index + 1` (`api.py:324-329`); the scan-for-matching-`rwp_id`
  pattern in A §3.5 is already used at `api.py:888-889`.
- **Spine paths are one node per timestep.** Tracking edges only go `t-1 → t`, so A §3.5
  cannot hit a two-packets-at-one-time case.
- **`group_velocity` duck-typing works.** `phase_velocity` touches only `.steps[].lon`
  and `.steps[].time`, so B §2's "reuse verbatim over `GroupStep`" claim holds.
- **B's post-hoc IoU filtering is not a bug.** Greedy assignment already gives each
  `curr` feature its max-IoU partner, so filtering after assignment is equivalent to
  filtering before. This was checked expecting a defect; there isn't one.

## 3. Design A — findings

### A1. The acceptance test can pass for the wrong reason, and can barely fail

The most serious problem. Criterion 1 is "one spine track whose fitted center reaches
≥ 40°E by Apr 17."

- `scripts/diag_purple.py:28` slices `2011-04-12` to `2011-04-18`, hourly. **Apr 11 is
  not in the analysis window**, so criterion 1 (and `group_tracking_options.md` §4.1)
  names a date the existing diagnostic cannot produce.
- The 2026-08-07 assessment records a brand-new trough **at 30°E at t=26** (Apr 13 02Z).
  Criterion 1 allows until t≈120 to reach 40°E — roughly 94 hours of slack against a
  target already nearly satisfied on day two.
- There is no upper bound, no monotonicity requirement, no continuity requirement, and
  no requirement that the center's *speed* match anything physical. A tracker that
  simply snaps to the strongest trough in the sector passes.

Criterion 1 must become a **rate with an uncertainty bound and a sign**, not a finish
line: an expected c_g range, a continuity requirement on the center series, and a
requirement that the estimate's uncertainty exclude c_p.

### A2. "No threshold anywhere" is not true — the threshold moved upstream

§3.3 sells the design on being threshold-free, "so nodes cannot discretely enter/leave
anything." But packet membership is decided by identification, and that decision is
unstable by construction:

- `get_ranked_paths` selects node-disjoint paths greedily by weight
  (`rwp_graph.py:461-471`).
- `reassign_orphans` splices an orphan on and **truncates the path at the splice
  point** — `paths[pi] = [*path[:j+1], o]` (`rwp_graph.py:519-537`). Everything beyond
  `j` is re-orphaned and may reattach elsewhere on a later iteration.
- The codebase states it outright: the RWP group is the thing "whose membership flips
  between timesteps" (`feature_tracks.py:3-5`). That sentence is the stated reason the
  feature-track layer exists.

Nodes therefore *do* discretely enter and leave the profile between timesteps. The
historical zigzag mechanism has not been eliminated; it has been relocated from a raster
threshold to path membership. This does not sink the design, but the document must own
it, and the acceptance criteria must include a diagnostic for it — e.g. node-set
Jaccard between consecutive timesteps reported alongside the center series.

Related: `get_ranked_paths` returns paths with `len(p) >= 2` (`rwp_graph.py:544`). The
"4–8 nodes" premise both documents rely on is **nowhere evidenced**, and the floor is 2.

### A3. The fit is weaker than claimed, and its bias drifts in the phenomenon being measured

- At **n = 3** a least-squares parabola interpolates exactly — zero residual, one node's
  amplitude fully determines the vertex. "Robust to single-node pulsing" is false in
  that regime and the `len(s) < 3` guard does not catch it. At n = 4 there is one degree
  of freedom.
- A **global** parabola over a localized packet is fit by the tails, not the peak. §7
  risk 3 acknowledges the asymmetry bias and dismisses it as "smooth in time, so c_g is
  barely affected." That is the wrong dismissal: downstream development *is* systematic
  leading-edge growth, so the asymmetry evolves monotonically over the lifecycle and the
  vertex bias drifts monotonically with it — a direct additive contamination of the
  slope being measured. "Smooth in time" is precisely what makes it dangerous for a
  slope estimator.
- **The Gaussian rejection rationale in §4 is technically wrong.** `log w` is quadratic
  in `s` for a Gaussian, so a Gaussian fit is linear least squares via `np.polyfit` on
  `log w` (amplitude-weighted, to stop the tails dominating). No `scipy.optimize`, no
  new failure modes beyond `w > 0`. The stated reason for rejecting it does not hold.

### A4. Crest/trough asymmetry is unaddressed, and is structural here

The association graph is bipartite — edges only `max ↔ min` (`rwp_graph.py:141`) — so
path nodes strictly **alternate crest, trough, crest, trough**. Ridge/trough amplitude
asymmetry is a well-known finite-amplitude signature, so `w(s)` carries a systematic
alternating bias superimposed on the envelope, and a single parabola's vertex is pulled
toward the stronger species. As the packet goes nonlinear that asymmetry grows —
again a time-drifting bias in the slope. **Neither document mentions this.**

Cheap fix worth building in from the start: fit crests and troughs separately and
average the two vertices (or normalise per species). It also yields a free
self-consistency check — if the two vertices diverge, the profile is not envelope-like
and the estimator should say so rather than return a number.

### A5. §3.6's justification for not smoothing is backwards

`phase_velocity` (`feature_tracks.py:227-237`) sums shortest-arc `dlon` over consecutive
pairs and divides by `(t_last - t_first) * dt`. That telescopes: it is a function of the
two endpoints alone. §3.6 says it is "endpoint-dominated, so smoothing would not change
it materially, and raw keeps it honest." Endpoint-*determined* means the opposite —
endpoint noise passes through at unity gain, and the endpoints are the least reliable
points in the series (first and last timesteps are where node counts are smallest and
membership least settled).

Use a least-squares slope over all steps and report its standard error. That also
removes the inconsistency in which the plotted (smoothed) track visibly does not have
the reported slope.

### A6. The spine bet's evidence is thinner than §7 implies, and one measurement cuts against it

§7 risk 1 cites the 2026-08-07 assessment for "this layer works." That assessment is a
**self-declared carry-forward seed entry**, and its Verdict line *"the RWP-level tracker
works"* has **no supporting Wins bullet and no source citation** — every other claim in
that document carries one. It is the single unsourced sentence in the file, and it is
the one the design is built on.

The independent evidence points the other way. `results/method_comparison_sweep.csv`
gives Zimin-only area **0.29** against WAPER-only **0.04**: WAPER footprints are close
to a strict *subset* of the envelope, i.e. systematically truncated relative to true
packet extent. The spine bet requires that "new leading-edge troughs are born *inside*
the moving footprint" — at the leading edge, which is exactly where that 0.29 excess
lives. The measurement most relevant to the bet is the one that contradicts it.

### A7. The failure taxonomy is one-sided — over-connection is the likelier failure and is uncovered

At the stated operating point (`track_pruning_threshold=8000` km,
`track_weight_threshold=None`): at 45°N, 8000 km is ≈ **101° of longitude per hourly
step**. The distance gate is inert. The spine is therefore effectively "any nonzero
energy overlap", and `get_track_paths` maximises *summed* edge weight
(`tracking_graph.py:167-176`), which rewards path length — a greedy walk that chains
through whatever overlaps.

The realistic failure is not a spine that breaks. It is a spine that never breaks and
quietly walks across distinct packets, producing a center that marches east
convincingly and **passes criterion 1**. §5's failure protocol routes only a *break* to
Design B; there is no protocol for the over-connected case, and criterion 1 does not
detect it. Criterion 2 partially guards it (a packet switch should produce a
non-adjacent handoff), which means criterion 2 is doing far more work than its framing
suggests.

### A8. Criterion 2 is brittle as a binary

"Every emitted handoff has `graph_adjacent=True`" fails on a single carrier that skips a
node because the intervening node has no lineage — physically unremarkable, mechanically
non-adjacent. Make it a reported rate against a stated bar, not pass/fail.

### A9. Merge/split is discarded, then implicitly relied on

§3.5 states the design does not consume merge/split structure. But downstream
development physically involves packets merging, and criterion 2's entire justification
is "energy flux flows along the waveguide." The two positions are in tension.

### A10. Implementation order tests the bet last

Steps 1 and 4–6 (`cluster_id`, handoffs, IO) exist to serve criterion 2. The actual gate
— does the spine hold? — needs only steps 2–3 plus a throwaway script. Reorder so the
answer arrives before the surface area is built.

## 4. Design B — findings

### B1. The mitigation ladder targets the wrong welding mechanism

§5's rungs 1–2 are path-only spatial edges, weak–weak exclusion, and a
`min_temporal_iou` gate. None of them touch the mechanism that will actually weld
components.

Within a timestep, paths are node-disjoint (`rwp_graph.py:461-471`), so spatial edges
cannot weld two packets. Welding happens when **one extremum sits on path A at time t
and on path B at t+1**. Its own temporal edge is then a strong–strong, high-IoU match —
the same physical feature, in the IoU 0.84–0.94 range the purple diagnostic recorded —
and it fuses two lifecycle components. Membership flipping is not a tail case: it is
what `feature_tracks.py:3-5` documents as normal RWP-group behaviour, and what
`reassign_orphans`' path truncation manufactures every timestep.

The giant component is therefore the expected outcome, not a risk to be gated, and the
gates gate edges that were never the problem. Only rung 3 (time windowing) bounds it —
and windowing defines packet identity by the analysis window, which is circular, and §5
explicitly punts the Layer-2 climatology that windowing cannot serve. That climatology
is a stated product of the validation program, so **B as written has no path to the main
scientific deliverable.**

### B2. It never actually computes a ridge

The document is named for the amplitude ridge and sells the graph-Hovmöller picture.
But §3.3 applies Design A's **unimodal global parabola** to a component that the same
paragraph concedes "may span several packets" at one timestep. A single vertex over a
multimodal amplitude field is neither a ridge nor a packet center. §3.5 then relegates
the ridge to the export: *"The 'ridge across lineages' picture is recovered in the
export, not in the estimator."* That sentence concedes the headline mechanism is
undesigned.

There is also no continuity constraint between timesteps beyond the unwrap anchor, so
the center hops whenever the global peak swaps between sub-packets — reintroducing the
exact zigzag `group_tracking_options.md` §2 blamed on centroids, now at component scale.
A ridge estimator needs continuity (dynamic programming / shortest path through the
lineage × time plane, seeded from the previous center). That is the real work and it is
not in the document.

### B3. Concrete bug in the temporal-edge construction

§3.1 builds temporal edges with two independent calls:
`match_features(strong_t, strong_{t+1} + weak_{t+1})` and
`match_features(weak_t, strong_{t+1})`.

`match_features` guarantees "each `curr` claimed by at most one `prev`" **only within a
single call** (`feature_tracks.py:66-72`). `track_features` avoids the collision by
restricting its second call to *unmatched heads* (`feature_tracks.py:148-151`); B drops
that restriction. So a `strong_{t+1}` feature can receive edges from both a `strong_t`
and a `weak_t`, welding two lineages — and §3.4 defines lineages as connected components
of exactly this temporal subgraph. The stated invariant "a weak feature may anchor at
most one end" is not enforced by the scheme described.

### B4. Smaller defects

- **`shared=True` guards an impossible state.** §3.1's "a node on two packets' paths
  keeps the first `rwp_id`" cannot occur: path selection is node-disjoint
  (`rwp_graph.py:461-471`) and orphan reassignment splices to exactly one path
  (`rwp_graph.py:519-537`). Dead code in the design.
- **§3.4 lineages can branch.** Connected components of the temporal subgraph include
  splits, so a "lineage" can hold two nodes at the same timestep; `phase_velocity`'s
  pairwise formula over such a set is undefined. Needs an explicit rule.
- **The tripwire is far too permissive.** `node_share > 0.5` as the giant-component
  alarm: a component holding 49% of a season's nodes is already meaningless as "a packet
  lifecycle" and fires nothing. Trip on longitudinal extent and time span of the largest
  component, at a share nearer 0.05–0.1.

## 5. Cross-cutting findings

### C1. The arithmetic of the target case may not support the physics being claimed

Neither document states an expected c_g or c_p, and neither checks against a dispersion
relation. On the project's own recorded numbers it does not obviously close:

- Required center progression: 309°E → 40°E is ~91° east over Apr 12–17 ≈ 120 h →
  **c_g ≈ 0.76°/hr**.
- The 2026-08-07 assessment and the `project_feature_tracks` memory both record the
  constituent troughs "each creep east **~1°/hr** independently" → **c_p ≈ 1°/hr**.

That gives **c_g < c_p**, inverting the `c_g > c_p` Layer-1 invariant both designs lean
on (A §3.6 makes it the reason the two velocity formulas must be identical). Either the
recorded ~1°/hr is loose shorthand, or the 40°E/Apr 17 target is wrong, or the case is
not the clean group-velocity demonstration it has been framed as.

**Resolve this on paper before writing code.** It determines whether the acceptance test
is testing the right sign, and it is an hour of arithmetic against a full design cycle.

### C2. The synthetic test cannot fail for the reasons the design will fail

`v(λ,t) = A(λ − c_g·t)·cos(k(λ − c_p·t))` at 20% tolerance is a constant-shape,
symmetric, equal-crest-and-trough packet. Every bias identified in A3 and A4 is **zero
by construction** in that field.

Make it hard: growing/decaying amplitude, an asymmetric envelope, unequal crest and
trough amplitudes, and node birth/death at the leading edge. A test that cannot
distinguish a working estimator from a biased one tells you nothing when it passes.

### C3. No sensitivity plan for the parameters that determine the answer

Both documents advertise "no `WaperConfig` changes" as a virtue. But the entire
diagnostic is a functional of identification's node set, which is set by GT / ST /
`penalty_length_scale_km` / `lat_gate` — and the 2026-08-07 assessment records that
**`lat_gate` has never been swept**, four months after shipping. A c_g number not shown
stable under those is not yet a result. B at least sweeps its own knob; A sweeps nothing.

### C4. One case, and the A→B gate is decided on it

Both designs live or die on a single event, and the gate choosing between them is a
single run. Name a holdout case before implementing, or "A failed, switch to B" is a
coin flip on one realization. Relatedly, the gate wording — "demonstrably fails at the
spine, recorded in `assessments/`" — specifies neither a numerical criterion nor who
decides. That will be argued when it matters.

### C5. Document churn and gate mechanics

`envelope_track_hybrid_plan.md` was committed in `7401690` and superseded by documents
written hours later. That is acceptable as design iteration, but the disposition edits
in A §9 should not be made until the C1 arithmetic is resolved — three plans currently
point at an invariant that may have the wrong sign for the acceptance case.

## 6. Recommendation

**Build A**, after the following changes. None of them are large; all of them are
cheaper than discovering the problem after implementation.

1. **Fix criterion 1** (A1): correct the date window to the actual slice, state an
   expected c_g range with an uncertainty bound, require continuity of the center
   series, and add an explicit over-connection check (per-timestep node-set Jaccard,
   spine footprint area and centroid jumps).
2. **Least-squares slope with standard error** instead of the endpoint formula (A5).
3. **Handle crest/trough species asymmetry** in the fit, and use the two-species
   agreement as a self-consistency check (A4).
4. **Toughen the synthetic test** as in C2.
5. **Resolve the c_g vs c_p arithmetic** before any code (C1).
6. **Reorder implementation** so the spine bet is probed first (A10).

**Fastest de-risker — do this before writing any module code.** A throwaway script over
the purple window that dumps: spine path lengths, the nodes-per-packet distribution,
node-set Jaccard between consecutive timesteps, and the raw fitted-center series. That
answers A2, A3, A6 and A7 empirically in an afternoon, and tells you whether A or B is
the right build without committing to either.

**For B**, if it is ever reached: B1 (a welding mechanism the ladder actually addresses)
and B2 (a continuity-constrained ridge estimator) are unbuilt *design* work, not
implementation detail. The header's "no further design work" claim should be removed.

## 7. Code facts verified

| Claim under review | Verdict | Source |
|---|---|---|
| Node key is `(node_type, cluster_id)`, one per cluster per type | confirmed | `rwp_graph.py:117-118` |
| Association graph is bipartite `max ↔ min`; path nodes alternate | confirmed | `rwp_graph.py:141` |
| Identified paths are node-disjoint within a timestep | confirmed | `rwp_graph.py:461-471` |
| Orphan reassignment truncates the host path; membership churns | confirmed | `rwp_graph.py:519-537` |
| Paths can be as short as 2 nodes; "4–8 nodes" unevidenced | confirmed | `rwp_graph.py:544` |
| RWP group membership "flips between timesteps" | confirmed | `feature_tracks.py:3-5` |
| `match_features` one-prev-per-curr holds only within a call | confirmed | `feature_tracks.py:66-72` |
| `track_features` avoids the collision via unmatched-heads restriction | confirmed | `feature_tracks.py:148-151` |
| `Feature.cluster_id` already populated | confirmed | `feature_tracks.py:399` |
| `phase_velocity` is endpoint-determined (telescoping sum) | confirmed | `feature_tracks.py:227-237` |
| `get_track_paths` maximises *summed* edge weight (rewards length) | confirmed | `tracking_graph.py:167-176` |
| `track_pruning_threshold=8000` km default, `weight_threshold=None` | confirmed | `api.py:78-81`, `visualize_operating_point.yaml:18` |
| `rwp_info` keyed by `tuple(path)`, `rwp_id = index + 1` unique per step | confirmed | `api.py:324-329` |
| Purple window is `2011-04-12`–`2011-04-18`, hourly (Apr 11 excluded) | confirmed | `scripts/diag_purple.py:28` |
| Zimin-only area 0.29 vs WAPER-only 0.04 | confirmed | `results/method_comparison_sweep.csv:8-9` |
| "The RWP-level tracker works" | **unsourced** | `assessments/2026-08-07.md` §Verdict — no Wins bullet, no citation |
| B's post-hoc `min_temporal_iou` filter is equivalent to pre-filtering | confirmed (not a bug) | `feature_tracks.py:65-72` |
