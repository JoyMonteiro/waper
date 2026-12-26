# Revision Review — Design A and B after `group_tracking_design_review.md`

> **Status:** follow-up review, 2026-08-13; **applied to both plans the same
> day** — disposition and four application-time adjustments in §6. Reviews the
> same-day revisions of
> `graph_native_group_tracking_plan.md` (Design A) and
> `union_graph_group_tracking_plan.md` (Design B) against the 19 findings
> (A1–A10, B1–B4, C1–C5) of `group_tracking_design_review.md`.
>
> **Method:** disposition checked for every original finding (§2); every *new*
> mechanism introduced by the revision checked against code on `main`
> (`7401690`). New findings are numbered **R1–R7** so they can be cited when the
> plans are amended again. Code facts in §5.
>
> **Scope note:** design review. No new runs, no new figures.

## 1. Verdict

The revision is good-faith and substantially better. All 19 findings are engaged;
none is dismissed by assertion; the two claims that were simply wrong (A5's
endpoint rationale, A3's Gaussian rejection) are retired in plain language, and B
withdraws its "no further design work" header rather than papering over §0.1/§0.2.
The C1 gate now cites the correct dispersion algebra — `c_gx − c_px =
2βk²/(k²+l²)² > 0` checks out.

Three defects block implementation, two of them **introduced by the fixes**:

- **R1** — the A3 fix (`n ≥ 4`) and the A4 fix (species split) multiply. Together
  they require **8 nodes per path** for the quadratic to fire, so the estimator
  collapses to the **centroid** in the normal case — the exact estimator
  `group_tracking_options.md` §2 blames for the historical zigzag. The two fixes
  are individually right and jointly self-defeating.
- **R2** — `jaccard_prev` (the new A2 churn diagnostic) and `path_adjacency`
  (criterion 2's whole mechanism) both compare `cluster_id` **across timesteps**.
  Cluster IDs are re-drawn from scratch every timestep by DBSCAN plus a running
  counter (`topology.py:225-261`); they carry no cross-timestep meaning. Both
  mechanisms are currently no-ops that will return plausible-looking numbers.
- **R3** — B's retuned giant-component tripwire fires on the **success** case,
  making its criterion 5 unsatisfiable by a correct run.

R2 is partly my own miss: the first review's §2 blessed the `(node_type,
cluster_id)` join key as "sound" — true within a timestep, which is all
`lineage_map` needs, but Design A §3.7 also uses it across timesteps and I did not
flag it. It was in the original A; the revision inherited it and added a second
consumer.

None of the three is expensive to fix. §4 lists the changes.

## 2. Disposition of the original 19 findings

| # | Disposition | Note |
|---|---|---|
| A1 acceptance test unfalsifiable | **fixed** | rate + CI + continuity + over-connection; window corrected to Apr 12–18. New circularity → **R5** |
| A2 threshold moved upstream | **owned** | §3.3 says "relocated, not eliminated" and adds a churn diagnostic — but the diagnostic is broken → **R2** |
| A3 fit weaker than claimed | **overcorrected** | `n ≥ 4` guard right, Gaussian rationale retired correctly; interacts with A4 → **R1** |
| A4 crest/trough asymmetry | **wrong mechanism** | real problem, but split-and-average halves n → **R1** |
| A5 endpoint velocity formula | **fixed cleanly** | LS slope + stderr, like-for-like c_p, plotted/reported now consistent. No residue |
| A6 spine evidence overstated | **fixed cleanly** | unsourced sentence named as such; the 0.29/0.04 measurement cited *against* the bet in the plan's own risk section |
| A7 over-connection uncovered | **fixed** | promoted to risk 2, detectors added, failure protocol counts a walking spine as failure. One detector depends on R2 |
| A8 criterion 2 brittle binary | **fixed** | ≥ 80% rate + individual disposition |
| A9 merge/split tension | **fixed** | owned in §3.5, routed to raw `_tracking_graph` inspection |
| A10 implementation order | **fixed** | gate is now step 3, before handoff/IO surface |
| B1 mitigation ladder misaimed | **fixed as debt** | registered in §0.1 as unbuilt design work; the climatology gap is stated, not hidden |
| B2 no ridge estimator | **fixed as debt** | §3.3 marked undesigned; first attempt kept and labelled insufficient — good practice |
| B3 temporal-edge collision | **fixed correctly** | verified §5. Achieves one-prev-per-curr by restricting the *curr* side, where `track_features` restricts the *prev* side — different route, valid result |
| B4 smaller defects | **partly fixed** | `shared=True` → assert ✓; branch-reduction rule ✓; tripwire retuned in the wrong direction → **R3** |
| C1 c_g vs c_p arithmetic | **fixed as gate** | §0.1; dispersion algebra correct. Circularity → **R5** |
| C2 synthetic test too easy | **fixed cleanly** | variants (a)–(d) target exactly the biases A3/A4 named, and record bias *sign* |
| C3 no sensitivity plan | **fixed** | `lat_gate` × GT sweep as criterion 5 |
| C4 one case, coin-flip gate | **fixed** | numerical failure criterion + named decider + holdout. Gate placement → **R6** |
| C5 document churn | **fixed** | §9 edits deferred; options note header updated honestly, body preserved as the decision-time record |

## 3. New findings

### R1. The A3 and A4 fixes multiply, and the product is the centroid — blocking

A §3.3 now requires, **per species**, `n >= 4` for the quadratic branch, and
`method = "quadratic"` only "iff both species fits were quadratic and agreed".

The association graph is bipartite (`rwp_graph.py:141`), so a path of N nodes has
≈ N/2 per species. The quadratic therefore needs **N ≥ 8** to fire at all. Against
that:

- the identification floor is **2** (`rwp_graph.py:544`);
- the "4–8 nodes" premise is unevidenced, and the revision says so twice — so the
  planning assumption itself puts per-species n at **2–4**;
- at per-species n = 4 the quadratic has **one** degree of freedom, i.e. the
  regime A3 flagged as barely better than interpolation.

So on the design's own stated numbers, the fallback is not a fallback: it is the
estimator. And the fallback is `s_peak = Σ s·w / Σ w` — an amplitude-weighted
centroid over a node set that §3.3 concedes "churns by construction". That is the
mechanism `group_tracking_options.md` §2 identified as the source of the
historical zigzag, and the fitted peak was the stated reason the design improves
on it. The two fixes are individually correct and jointly undo the design's
premise.

Two smaller consequences of the same construction:

- When one species is quadratic and the other falls back, §3.3 still averages "the
  two species vertices" — mixing a parabola vertex with a centroid into one
  number. Incoherent as an estimator; the `method` label records it but nothing
  acts on it.
- The divergence bound is "half the mean **same-species** node spacing" ≈ one
  full inter-node spacing. On a 4–8 node packet that permits the two vertices to
  disagree by 15–25% of the packet's extent before flagging. Loose.

**Fix — a joint fit with a species term, not a split.** A4's actual defect is an
*alternating amplitude offset* superimposed on the envelope. That is one extra
parameter, not a halved sample:

```
log w_i  =  a·s_i²  +  b·s_i  +  c  +  d·χ_i        χ_i = 1 for crests, 0 for troughs
```

linear in `(a, b, c, d)`, solved by weighted least squares with weights `w_i` (so
the log doesn't let the tails dominate — the amplitude weighting A3 already
specified). `w = scalar² > 0` always at a surviving extremum, so the log is safe.
This gives:

- **N ≥ 5** instead of N ≥ 8, and at N = 8 it has 4 dof where the split scheme has
  1 dof per species;
- a single vertex `s_peak = −b/(2a)`, so no averaging of unlike quantities;
- `d` **is** the crest/trough asymmetry, reportable per step — and its monotonic
  growth over the lifecycle is the finite-amplitude signature A4 was worried
  about, now measured instead of merely defended against;
- this is the weighted log-quadratic = Gaussian fit that A3 established is plain
  linear least squares. §4's table already names it "the designated first
  alternative"; it should be the primary.

If a joint fit is rejected, the minimum viable variant is: normalise each species
by its own mean `w`, then fit one quadratic over **all** N nodes — still N ≥ 4
total, not 8.

**Also add a vertex uncertainty.** Propagate the fit covariance through
`−b/(2a)` (delta method) to get `s_peak_stderr` per step. That is what should
drive the self-consistency flag (vertex CI wider than a node spacing → not
envelope-like), and it feeds R4.

### R2. Cross-timestep `cluster_id` comparison — two mechanisms are no-ops. Blocking

Cluster IDs are assigned per timestep, from scratch:

- `topology.py:225` initialises `prev_cluster_id = 0` for that timestep;
- IDs are handed out region by region over `region_array`, built from that
  timestep's `point_region_id` (`topology.py:221-223`), with DBSCAN labels offset
  by a running counter (`topology.py:243-253`);
- leftover points get sequential singleton IDs (`topology.py:256-259`);
- the result is written to that timestep's PolyData (`topology.py:261`).

An extremum's `cluster_id` is therefore a function of **how many clusters exist in
every lower-indexed region at that timestep**. A region appearing or vanishing
anywhere upstream renumbers everything after it. A physically stationary trough
gets a different ID from one hour to the next.

The corroboration is the feature layer itself: `feature_tracks` matches extrema by
**footprint IoU** (`feature_overlap`), and its docstring frames the extremum as the
thing that "moves continuously" while RWP-group membership flips
(`feature_tracks.py:3-5`). That matcher exists *because* there is no persistent ID.

Two revised mechanisms assume otherwise:

1. **`jaccard_prev`** (A §3.1, §3.5 step 2) — "node-set Jaccard (keyed
   `(node_type, cluster_id)`) between this step's identified path and the previous
   step's". Comparing two independently-drawn label sets. It will return numbers
   in [0,1] that mean nothing, and it is a named detector in acceptance criterion 1
   ("sustained Jaccard collapse < 0.2 for more than 6 consecutive hours"). A
   meaningless number wired to a pass/fail bar is worse than no diagnostic.
2. **`path_adjacency`** (A §3.7) — "the two carrier nodes are consecutive along
   one identified RWP path at time `t-1` or at time `t`... Node identity across the
   two timesteps is by `(node_type, cluster_id)` at the respective timestep."
   `carrier_prev` is a key at t−1; testing adjacency *at time t* requires locating
   it in time t's graph. Same defect — and this is the entire content of criterion
   2, which A7 established is carrying more weight than its framing suggests.

`lineage_map`'s key `(time, node_type, cluster_id)` is **fine** — it is
within-timestep and that is all it needs.

**Fix — route both through lineages, which is the correspondence that exists.**

- `jaccard_prev` → Jaccard over the *lineage ids* of the path's nodes at t vs
  t−1, via `lineage_map`. Nodes with no lineage count as distinct singletons, so
  unattached nodes register as churn rather than vanishing from the comparison.
  This measures the physically meaningful thing: did the same extrema stay in the
  packet.
- `path_adjacency` → resolve `carrier_prev` to its lineage, take that lineage's
  node **at time t** (which has its own time-t `cluster_id`), then test
  path-consecutiveness within time t. Symmetric fallback at t−1 via
  `carrier_curr`'s lineage. If neither lineage spans both timesteps, adjacency is
  **undefined** — report it as a third state, not as `False`, or the ≥ 80% rate in
  criterion 2 silently penalises lineage death.

Consequence for the API: `build_group_tracks(waper)` now needs the feature tracks
as an input. §2's architecture diagram already runs `track_features()`; make the
dependency explicit in the signature rather than reaching for `waper` internals.

### R3. B's retuned tripwire fires on the success case — blocking for B

B §3.2 now trips on **any** of: `node_share > 0.05`, longitudinal extent > 120°,
or time span > 7 days. B §6 criterion 5 then requires that on the purple run "the
largest component stays under the §3.2 tripwire (no trigger fires)".

On the purple case that is unsatisfiable by a *correct* result:

- the window is Apr 12–18, ~6.5 days — a real lifecycle spanning it sits at the
  edge of the 7-day trigger;
- a single packet holding a large share of a 7-day window's nodes is normal, and
  §3.2 says so ("a real lifecycle can hold a large node share of a 7-day
  window") — which directly contradicts criterion 5's "no trigger fires";
- the target behaviour is a packet propagating from ~300–320°E to 40°E. That is
  ~90–100° of propagation *plus* the packet's own instantaneous width (~40–60°),
  so the component's total longitudinal extent exceeds 120° **precisely when the
  design works**.

The measure conflates propagation with welding. A component's total lon extent
over all times cannot distinguish "one packet that travelled far" from "two
packets welded".

**Fix — measure within a timestep, where the distinction lives.**

- replace total `lon_extent` with **max over timesteps of the within-timestep
  longitudinal extent** of the component's nodes. A real packet is bounded at any
  instant no matter how far it propagates; a welded component is not.
- add the sharpest available test: the count of timesteps at which the
  component's nodes form **two or more spatially separated groups** (gap greater
  than, say, one packet width). Two packets coexisting inside one component at the
  same time *is* welding; propagation never produces it.
- make `node_share` conditional on run length, or drop it for case-study windows —
  §3.2 already concedes it is not operative there, so it should not be in the
  criterion-5 conjunction.

### R4. The fit-quality label has no teeth

`GroupStep.fit` ∈ {"quadratic", "centroid", "diverged"} is defined (§3.3), carried
(§3.1) and exported (§3.8) — and then never consumed. `group_velocity` is
`ls_zonal_speed` over **all** `GroupStep.lon` (§3.6), diverged and centroid steps
included, unweighted. No acceptance criterion bounds the fraction of non-quadratic
steps.

So the A4 self-consistency check the revision added exists as a column in a
dataframe and changes no outcome. Under R1 it would be marked "centroid" on nearly
every step and the reported c_g would be unaffected.

**Fix:** with `s_peak_stderr` from R1, weight the LS slope by inverse center
variance (which also propagates a defensible c_g stderr, replacing the residual-only
one in §3.6). Add to criterion 1: report the fraction of steps by `fit` method, and
fail if `"diverged"` exceeds a stated share — the number to be calibrated by the
§0.2 probe alongside the continuity bars.

### R5. §0.1 partly defines the answer that criterion 1 tests

§0.1 produces "the expected c_g range, its uncertainty, and its sign relative to
c_p", which is then "pasted into acceptance criterion 1". Two of its three inputs
are eyeball readings of the same purple case the criterion evaluates ("re-read the
2026-06-19 purple diagnostic and extract the actual ridge timing"). Criterion 1 then
largely asks whether the estimator reproduces that reading.

Not vacuous — reproducing a hand-read ridge is worth something — but it should not
be the binding constraint. The **independent** leg is the third input: the
dispersion relation with `k` from observed node spacing. That one can be wrong in a
way the eyeball cannot.

**Fix:** state in §0.1 which of the two the criterion binds on. Recommended: the
dispersion-relation magnitude is the bar, the sign relation (`c_g > c_p`, guaranteed
by `2βk²/(k²+l²)² > 0`) is the hard invariant, and the eyeball timing is recorded as
a consistency check that can disagree without failing the run.

### R6. §0.3's holdout gate blocks work it does not need to

§8 step 0 blocks **all module code** on §0.1, §0.2 and §0.3 jointly. But §0.3's
holdout is "not used during development, run once at acceptance" — it gates
*acceptance*, not `fit_amplitude_peak`. As written, an unavailable second case
stalls pure-function work that has no dependency on it.

Also: §0.3 says "from ERA5", and `datasets/download_era5.ipynb` is mid-edit — but
suitable candidates are already on disk (`souders_v_1.nc`, `souders_v_2.nc`,
`event_winds_abs_1.nc`, `event_winds_abs_2.nc`,
`v_winds_300mb_nh_2022_2023.nc`). Naming one of those is a decision, not a
download.

**Fix:** move §0.3 to a pre-acceptance gate (before step 7); keep §0.1 and §0.2 as
pre-code gates, where they belong.

### R7. Minor

- **B §3.1 omits `max_displacement_deg`.** `match_features` takes it and
  `track_features` passes it through (`feature_tracks.py:145-149`). B's two calls
  should state the value, or the union graph's temporal edges silently differ from
  the feature layer's.
- **A §3.3's combined `w_peak`** is `np.interp` of the full profile at
  `s_peak`. Under the joint fit of R1 the fitted `exp(c + b·s + a·s²)` at the vertex
  is the natural estimate and does not depend on which node happens to sit nearest
  the center.

## 4. Recommendation

**Design A remains the right build.** Three changes before the §0.2 probe (they
change what the probe should dump), then two more before the §8 step-3 gate.

Before §0.2:

1. **R1** — replace split-and-average with the species-term joint log-quadratic
   (or, minimally, per-species normalisation + one fit over all N). Add
   `s_peak_stderr`.
2. **R2** — re-key `jaccard_prev` and `path_adjacency` through lineages; add the
   third "adjacency undefined" state. Make the feature-track dependency explicit
   in `build_group_tracks`.
3. **Add to the §0.2 probe:** the per-species node-count distribution (not just
   nodes-per-packet) — it is what decides whether *any* fit family has degrees of
   freedom, and it is the single number that determines whether R1's fix is
   sufficient or the whole fitted-peak premise needs revisiting.

Before the step-3 gate:

4. **R4** — make `fit` consume-able: inverse-variance-weighted slope, and a
   diverged-fraction bar in criterion 1.
5. **R5** — state which leg of §0.1 binds criterion 1.
6. **R6** — move §0.3 to pre-acceptance.

**For Design B**, if reached: **R3** joins §0.1 and §0.2 in its required-design
register. Its §0 debts are correctly stated and should stay stated.

**Unchanged from the first review:** the §0.2 probe before module code is still the
highest-value hour in the plan — and R1/R2 raise its value, because the per-species
count distribution decides the estimator and the lineage-keyed Jaccard is the honest
version of the churn number the probe is meant to produce.

## 5. Code facts verified (this review)

| Claim | Verdict | Source |
|---|---|---|
| `cluster_id` assigned per timestep by DBSCAN + running counter; no cross-timestep meaning | **confirmed** | `topology.py:221-261` |
| An extremum's ID depends on cluster counts in lower-indexed regions of that timestep | **confirmed** | `topology.py:225-253` |
| Feature layer matches by footprint IoU, not by ID (no persistent ID exists) | **confirmed** | `feature_tracks.py:3-5, 60-72` |
| `Feature.cluster_id` is the same-timestep graph attr (within-timestep join is sound) | confirmed | `feature_tracks.py:398-401` |
| `track_features` second call restricts the **prev** side (unmatched heads) to `curr_weak` | confirmed | `feature_tracks.py:143-150` |
| B's revised scheme restricts the **curr** side instead; still one-prev-per-curr — B3 genuinely fixed | **confirmed** | B §3.1 vs `feature_tracks.py:66-72` |
| `match_features` takes `max_displacement_deg`; B §3.1 omits it | confirmed | `feature_tracks.py:56-72, 145-149` |
| Association graph bipartite ⇒ ≈ N/2 nodes per species per path | confirmed | `rwp_graph.py:141` |
| Identified path floor is 2 nodes | confirmed | `rwp_graph.py:544` |
| Purple window Apr 12–18 hourly, coarsened 4×, `track_pruning_threshold=8000` | confirmed | `scripts/diag_purple.py:26-38` |
| 8000 km ≈ 101° lon per step at 45°N | confirmed | 8000 / (111.32·cos45°) = 101.6 |
| `c_gx − c_px = 2βk²/(k²+l²)² > 0` from `ω = Uk − βk/(k²+l²)` | **confirmed** | algebra; A §0.1 |
| No recorded path-length / nodes-per-packet evidence in `scripts/` or `results/` | confirmed | grep — §0.2 probe is genuinely needed |
| Candidate holdout datasets already on disk | confirmed | `datasets/{souders_v_1,souders_v_2,event_winds_abs_1,event_winds_abs_2,v_winds_300mb_nh_2022_2023}.nc` |

## 6. Application note (2026-08-13, same day)

All seven findings were re-verified against `main` and applied to both plans.
Four adjustments were made where the fixes as sketched in §3 were incomplete —
the review missed consequences of its own recommendations:

1. **R2's fix broke A §8's build order.** The lineage-keyed `jaccard_prev`
   runs inside `build_group_tracks` (old step 2), but its machinery —
   `TrackStep.cluster_id` and `lineage_map` — sat at old steps 4–5, and the
   §0.2 probe (pre-code) needs the same join. A §8 is reordered:
   `TrackStep.cluster_id` is now the one permitted pre-probe module change;
   `lineage_map` moves into step 2.
2. **The lineage-keyed Jaccard conflates churn with lineage-coverage gaps**
   (unattached nodes count as singletons by design — deliberate, but it means
   a collapse can be a coverage artifact). A now carries `n_attached` per step
   and the §0.2 probe records the coverage fraction, which calibrates both
   criterion 1's collapse bar and the bar in (3).
3. **Criterion 2's ≥ 80% rate needed a denominator rule** once adjacency
   became tri-state: the rate is over *defined* handoffs only, and the
   undefined fraction gets its own probe-calibrated bar (provisional ≤ 30%) —
   otherwise lineage death makes the criterion vacuous from the other
   direction.
4. **R4's inverse-variance weighting was undefined for non-gaussian steps**
   (the centroid fallback has no fit covariance). Convention fixed in A
   §3.3/§3.6: delta-method stderr for gaussian fits, weighted-mean stderr
   (`n_eff = (Σw)²/Σw²`) for centroid steps, `"diverged"` steps excluded from
   the slope and counted against the criterion-1 bar; per-step lon weights
   regularised by the grid spacing (NaN stderr → weight `1/δ²`).

Smaller decisions made while applying: `w_peak` under the joint fit is
evaluated at the species midpoint χ = ½ (the geometric mean of the two
species' envelopes — R7's suggestion made concrete); the log-space weight
power stays `w_i`, with `w_i²` (Guo) recorded as the alternative if the
synthetic variants fail — adopted via decision note, not sweep; the fit-method
label is renamed `"quadratic"` → `"gaussian"` (it is exp(quadratic), and
nothing is built yet so the rename is free); `max_displacement_deg` is stated
as `None`, matching the feature layer's working runs
(`feature_tracks_gif.py:61`); §0.3's holdout is *named* inside the §0.1 note
(pre-registered before development results exist) but *gates* only acceptance.

One deviation from §4's recommendation: R3 is fixed **in place** in B §3.2
(within-timestep extent + coexistence triggers, provisional bars, season-only
share/span triggers) rather than joining B's §0 register — the mechanism is
fully specifiable now, and deferring it would have manufactured a design debt
where none is needed. B's §0.1/§0.2 debts remain the genuine ones.
