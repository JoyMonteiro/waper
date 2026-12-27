# Connecting Phase and Group in the Graph Representation — Options Note

> **Status:** discussion note, 2026-08-13. Written in response to Joy's concern about
> the committed envelope-track hybrid design
> (`envelope_track_hybrid_plan.md`): adopting the Zimin/Souders envelope as the
> identity spine means eventually reproducing their flow-dependent (streamline)
> Hilbert transform for parity — defeating the purpose of the graph representation —
> and the envelope is a poor representation in exactly the corner cases (amplitude
> variation over time, nonlinear lifecycle stages; Ghinassi et al. 2018) that
> motivated the graph approach. The question posed: **can we connect phase and group
> within the graph representation itself?**
>
> Answer: yes. This note explains the mechanism and lays out three options with a
> recommendation. On a decision, `envelope_track_hybrid_plan.md` gets redrafted (or
> confirmed) accordingly.
>
> **Update 2026-08-13 (later the same day):** Options A and B are now written out as
> full designs so implementation can start without further design work:
> - **Design A:** `graph_native_group_tracking_plan.md` (recommended; build first)
> - **Design B:** `union_graph_group_tracking_plan.md` (gated fallback — build only
>   if A's spine demonstrably fails the purple acceptance test, failure recorded in
>   `assessments/`)
>
> This note stays as the decision record; §3 below is the short form of both.
>
> **Update 2026-08-13 (design review):** both designs were critically reviewed
> (`group_tracking_design_review.md`) and amended in place. Corrections that bear
> on this note's record — the body below is left as written, as the record of
> what was believed at decision time:
> - §2's "4–8 nodes" is unevidenced; identified paths can be as short as 2 nodes
>   (`rwp_graph.py:544`). The nodes-per-packet distribution is measured by Design
>   A's §0.2 probe before implementation.
> - §4's window is wrong: the purple diagnostic slices **Apr 12**–18
>   (`scripts/diag_purple.py:28`); Apr 11 is not in the analysis window (review A1).
> - §4's criterion 1 ("reaches ≥ 40°E by Apr 17") is superseded by Design A §5's
>   rate-based criterion — the finish-line form could pass for the wrong reason
>   (review A1/A7).
> - The c_g vs c_p arithmetic does not obviously close (the target implies
>   c_g ≈ 0.76°/hr while the record has troughs creeping ~1°/hr — review C1);
>   resolving it on paper is now Design A's gate §0.1, before any code.
> - §3 Option A's "The 2026-08-07 assessment records that this layer works" cites
>   that file's one unsourced sentence (review A6); the spine bet is *tested* by
>   A §0.2, not assumed.
> - Design B's "no further design work" claim is withdrawn (review B1/B2): its
>   anti-welding mechanism and ridge estimator are unbuilt design work, registered
>   in its §0.

---

## 1. The key observation: the graph already *is* a flow-dependent envelope

For a modulated wavetrain, the envelope touches the carrier **exactly at the
carrier's extrema** — at a crest or trough, |v| = A. WAPER's nodes *are* those
extrema. Therefore:

> **The node amplitudes along an RWP path are exact point-samples of the envelope,
> taken along the waveguide.**

This is precisely what Zimin (2006)'s streamline Hilbert transform tries to
approximate continuously — with all its baggage (linearization, smoothing,
latitude-band artifacts, prescribed background flow). The parity worry inverts: we do
not need to reproduce their flow-dependent transform to "keep up"; **their transform
is a continuous approximation of what the graph computes discretely.**

And in the Ghinassi corner cases — finite-amplitude, non-wavelike stages — the
Hilbert envelope becomes ill-defined while node amplitudes remain perfectly
meaningful. That is exactly where Pandey et al. (2020) Fig. 7 (the April-2011
forecast bust) showed the graph winning.

## 2. What was actually missing

Not an envelope — the observation that **group velocity lives in the amplitude
distribution over the nodes, not in the motion of any node.**

Downstream development, in graph terms: the amplitude peak hands off from node *k* to
its graph-neighbor *k+1* while both nodes stay nearly stationary. The purple-track
diagnostic (2026-06-19) showed exactly this — three trough lineages each creeping
~1°/hr in longitude, while the *amplitude ridge* marched east across them at group
velocity. The feature tracker was correct (IoU 0.84–0.94 throughout) and still could
not express the answer, because the answer is a property of the amplitude field over
lineages, not of any lineage.

### Why the old centroid zigzagged (and why this doesn't)

The historical zigzag came from **thresholded-footprint centroids**: nodes discretely
enter/leave the threshold, and crest/trough amplitudes pulse as energy hands off, so
the centroid of the surviving region jumps. (Souders et al. saw the same thing — their
fix was brute force: T21 spatial + 24-h temporal smoothing of the WPA field before
tracking, plus tracking envelope *local maxima* rather than centroids, plus an
eastward-biased search box.)

A **fitted amplitude peak over all nodes of the component** has no threshold cliff
and is robust to single-node pulsing: fit a smooth profile (parabola or Gaussian) to
(position-along-path, |v|) over the 4–8 nodes and take the fitted peak as the packet
center. Any residual wobble is damped by lightly smoothing the resulting **1-D center
time series** — not the field, so no phase distortion of the data.

---

## 3. The three options

### Option A — Graph-native, minimal (RECOMMENDED)

Three pieces; two already exist and work.

1. **Identity spine = the existing RWP-level tracking graph**
   (`waper/tracking/tracking_graph.py`, footprint-overlap based). The 2026-08-07
   assessment records that this layer works. It *should* hold identity through trough
   succession because the packet polygon moves slowly relative to its own size even
   as constituent troughs are born and die: new leading-edge troughs are born *inside*
   the moving footprint. Merges/splits are already encoded as node degree.
2. **Group diagnostic = amplitude profile along the path** (the new code, small).
   Per tracked packet per timestep: order nodes along the representative path; take
   |v| (or v² for an energy weighting) at each; fit a smooth profile; fitted peak =
   **packet center**. Its trajectory is the group track; its slope is c_g. Sibling
   function to the existing `phase_velocity`.
3. **Phase attachment = the existing feature tracks**
   (`waper/tracking/feature_tracks.py`). Node lineages hang off the packet spine.
   **Handoff events** become detectable and physical: the amplitude peak crossing
   from lineage *i* to lineage *j* is legitimate only if *i* and *j* are connected by
   a graph edge — energy flux flows along the waveguide, i.e. along the edges. This
   is the old "trough-to-trough handoff heuristic" (option b of the 2026-06-19
   decision) but constrained by the graph, so it stops being a heuristic.

The Zimin envelope retreats to **Layer-4 comparison only** (validation vs Souders is
a comparison exercise, not a tracker dependency). No Hilbert transform anywhere in
the tracker.

Everything from the past months converges instead of being discarded:

| Prior work | Role in Option A |
|---|---|
| RWP-level tracking graph | the identity spine |
| Feature-track layer | the phase lineages |
| Purple-track diagnostic | the acceptance test |
| Envelope-segmentation proposal (simplified variant) | component hygiene (still gated on the `lat_gate` sweep) |
| Method-comparison / Zimin code | Layer-4 validation harness, unchanged |

**Honest risk:** this bets that the tracking-graph spine holds identity through the
succession-of-troughs case — footprint overlap must bridge what lineage could not.
The purple case is the direct test. If the spine breaks there, fall back to Option B.

### Option B — Spatiotemporal union graph (fallback / more radical)

Build a lifecycle graph over the whole run: nodes = (timestep, cluster); edges =
**spatial adjacency** (association-graph edges within a timestep) ∪ **temporal
identity** (feature-track matches across timesteps). Then:

- A packet's lifecycle = a connected component of this union graph. New leading-edge
  troughs join the component via *spatial* edges even with no temporal parent — which
  is exactly how downstream development enters the structure.
- The group track = the **amplitude ridge** through the component in the discrete
  (lineage × time) plane — effectively a *graph Hovmöller*: lineage slopes give c_p,
  the ridge slope across lineages gives c_g.

Strictly more expressive than A (A's diagnostics can all be computed on B's
structure), and it does not depend on polygon-overlap identity at all. Costs: new
machinery, and a real **giant-component risk** — spatial ∪ temporal connectivity can
weld everything into one blob over a long run. Mitigations (component hygiene via
envelope segmentation or `lat_gate`, pruning weak temporal matches, ridge-based
watershed within large components) need genuine design work.

**Position:** documented fallback. Reach for it only if Option A's spine demonstrably
fails the purple test.

### Option C — Keep the external-envelope hybrid (the committed design)

Stay with `envelope_track_hybrid_plan.md`: smoothed Zimin envelope as the identity
spine, graph attached per timestep. Pros: identity layer is Souders-comparable by
construction (same field, smoothing, thresholds). Cons: the concerns that prompted
this note — creeping parity pressure toward the streamline transform, and a spine
that is least trustworthy precisely in the nonlinear/amplitude-varying corner cases
where the graph representation is strongest, i.e. where WAPER's scientific
differentiation lives.

---

## 4. Acceptance test (superseded 2026-08-13 — see Design A §5 and the update block above)

On `forecast_bust_hourly.nc` (coarsened 4×, lon %360-sorted):

1. One tracked packet (spine identity) continuous from the Atlantic sector
   (~300–320°E) around Apr 11–12 whose **fitted amplitude-peak trajectory** reaches
   ≥ 40°E by Apr 17.
2. ≥ 3 distinct trough lineages attach to it over its life, with the handoffs
   occurring only across graph-adjacent lineages.
3. Phase tracks still terminate at the purple seed's physical decay (t = 11) — that
   behavior was correct and must not be "fixed."
4. Synthetic unit test: modulated packet with prescribed c_g ≠ c_p (benchmark field,
   amplitude 30) — fitted-peak speed ≈ c_g, lineage speed ≈ c_p.

## 5. What happens to the committed design doc

- **Option A or B chosen:** `envelope_track_hybrid_plan.md` is redrafted around the
  graph-native spine. Its §7 plan-disposition table survives almost verbatim (the
  independent/retired columns are unchanged; the amendments to the validation and WD
  plans re-point from "envelope tracks" to "packet spine + group track"). The Zimin
  promotion (§2.1 of that doc) shrinks to a Layer-4-only cleanup or is dropped.
- **Option C chosen:** the committed doc stands as-is; this note is archived as the
  record of the considered alternative.
