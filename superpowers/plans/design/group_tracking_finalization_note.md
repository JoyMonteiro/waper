# Finalization Note — Group-Tracking Plans (Designs A and B)

> **Status:** session record, 2026-08-13. Documents the finalization pass that
> applied `group_tracking_revision_review.md` (findings R1–R7) to
> `graph_native_group_tracking_plan.md` (Design A) and
> `union_graph_group_tracking_plan.md` (Design B), including the verification
> performed, the defects found in the review's own fixes, and one deliberate
> deviation from its recommendations. The review's §6 carries the compact
> disposition; this note is the fuller narrative.
>
> **§5 (appended later the same day) records a second finalization pass** —
> findings F1–F3 from an independent read-through, of which F1 (the c_g − c_p
> resolution/conditioning squeeze) is the one that changes what the first two
> weeks should expect to learn.

## 1. Verification of the review (before applying anything)

Every load-bearing claim was re-checked against code on `main` (`7401690`).
All seven findings hold:

- **R2** — cluster IDs really are re-drawn per timestep from a running counter
  (`topology.py:225-261`), so the "two mechanisms are no-ops" claim is correct:
  `jaccard_prev` and `path_adjacency` as previously written compared
  independently-drawn label sets across timesteps and would have returned
  plausible-looking, meaningless numbers. The `feature_tracks.py:3-5` docstring
  confirms no persistent extremum ID exists — footprint-IoU lineages are the
  only cross-timestep correspondence in the codebase.
- **R1** — the association graph is strictly bipartite (`rwp_graph.py:141`,
  max↔min edges only) with a 2-node path floor (`rwp_graph.py:544`), so the
  N ≥ 8 arithmetic is right: the first revision's per-species `n ≥ 4` guard
  plus the species split made the centroid the de-facto estimator — the exact
  mechanism `group_tracking_options.md` §2 blames for the historical zigzag.
- **R3** — the tripwire logic checks out against the Apr 12–18 window in
  `scripts/diag_purple.py:28`: total longitudinal extent > 120° fires
  precisely when the packet propagates as intended (~90–100° of propagation
  plus 40–60° instantaneous width), and a real lifecycle spans the ~7-day
  window. B's criterion 5 was unsatisfiable by a correct run.
- **R4–R6** — verified from the plan text (unconsumed `fit` label; §0.1
  eyeball circularity; §0.3 gating all module code it does not need to).
- **R7** — `match_features` takes `max_displacement_deg`
  (`feature_tracks.py:47`) and B omitted it. Pinned the actual value: the
  feature layer's working runs use `max_displacement_deg=None`
  (`feature_tracks_gif.py:61`), so B now states `None` rather than inventing a
  number.

All seven findings were **accepted** — none was rejected on verification.

## 2. The self-critical part — the review's own fixes had four holes

Applying R1–R7 mechanically would have left new defects. Found while applying
(recorded compactly in the review's §6):

1. **R2's fix broke Design A's §8 build order.** The lineage-keyed Jaccard
   runs inside `build_group_tracks` (step 2), but its machinery —
   `TrackStep.cluster_id` and `lineage_map` — was scheduled at old steps 4–5,
   and the pre-code §0.2 probe needs the same join. A §8 is reordered:
   `TrackStep.cluster_id` is now the one permitted pre-probe module change
   (backwards-compatible one-field append); `lineage_map` moves into step 2.
2. **The lineage-keyed Jaccard conflates membership churn with
   lineage-coverage gaps.** Unattached nodes count as distinct singletons by
   design (churn, not silence), which means a Jaccard collapse can be a
   coverage artifact rather than welding. `GroupStep` now carries `n_attached`
   per step, and the §0.2 probe measures the coverage fraction before any
   collapse bar is frozen; flagged steps driven by coverage are dispositioned
   as coverage, not welding.
3. **Criterion 2's ≥ 80% rate needed a denominator rule** once adjacency
   became tri-state (adjacent / non-adjacent / undefined). The rate is now
   over *defined* handoffs only, with the undefined fraction bounded
   separately (provisional ≤ 30%, calibrated by the probe's lineage-coverage
   number). Without that bar, lineage death makes the criterion vacuous from
   the other direction.
4. **R4's inverse-variance weighting was undefined for centroid steps** —
   the centroid fallback has no fit covariance, so the weighted slope could
   not be computed as sketched. Convention fixed in A §3.3/§3.6: delta-method
   stderr for gaussian fits (through `−b/(2a)`); weighted-mean stderr with
   `n_eff = (Σw)²/Σw²` for centroid steps; `"diverged"` steps excluded from
   the slope and counted against a criterion-1 bar (provisional ≤ 20%);
   per-step longitude weights `1/(lon_stderr² + δ²)` regularised by the grid
   spacing, with NaN stderr (single-node steps) entering as weight `1/δ²`.

Smaller decisions made while applying:

- `w_peak` under the joint fit is evaluated at the species midpoint χ = ½
  (the geometric mean of the two species' envelopes) — R7's suggestion made
  concrete, removing the dependence on which node sits nearest the center.
- The log-space weight power stays `w_i`, with `w_i²` (the Guo linearisation)
  recorded as the alternative if the synthetic variants fail — to be adopted
  via decision note, not a sweep.
- The fit-method label is renamed `"quadratic"` → `"gaussian"` (it is
  exp(quadratic), and nothing is built yet, so the rename is free).
- §0.3's holdout is *named* inside the §0.1 note (pre-registered before any
  development results exist, so the choice cannot be shopped) but *gates*
  only acceptance (A §8 step 6), not module code.

## 3. One deliberate deviation from the review

The review's §4 recommended R3 join Design B's §0 required-design register.
Deviation: R3 is fixed **in place** in B §3.2 instead — the within-timestep
mechanism (max instantaneous longitudinal extent > 90°; coexistence: ≥ 2
groups > 30° apart at ≥ 2 consecutive timesteps; share/span triggers demoted
to season-scale runs only) is fully specifiable now, and deferring it would
have manufactured a design debt where none is needed. B's §0.1 (anti-welding)
and §0.2 (ridge estimator) remain the genuine debts.

## 4. State of the plans after this pass

**Design A is the final build plan.** Its estimator is the joint weighted
log-quadratic with a species offset term `d` (N ≥ 5 instead of N ≥ 8, and the
crest/trough asymmetry becomes a measured per-step quantity, `d_asym`, instead
of a defended-against nuisance). The vertex stderr drives both the diverged
flag (2·stderr vs mean node spacing) and the inverse-variance-weighted c_g
slope, so the fit-quality label now changes the reported number. All
cross-timestep comparisons are routed through feature-track lineages;
`build_group_tracks(waper, feature_tracks)` makes the dependency explicit.

**Design B stays a gated fallback** with its two genuine §0 debts intact. Its
tripwire no longer fires on the success case, and its test list gains the
far-travelled-single-packet regression (total extent > 120°, span ≈ window,
trips nothing).

**Nothing is implementable yet by the plans' own rules:**

1. §0.1 — the dispersion arithmetic note, which now also names the holdout
   and states which leg binds criterion 1 (the dispersion-relation magnitude
   binds; `c_g > c_p` is the hard invariant; the eyeball ridge timing is a
   non-fatal consistency check). Since F1 it additionally carries the
   decidability check and the two pre-registered failure branches (undecidable
   CI leg; inverted sign). **Joy signs off.**
2. §0.2 — the spine probe remains the first hour of real work. Its
   per-species node-count distribution is the single number that decides
   whether the joint fit's premise survives contact with the data; it also
   calibrates the continuity, diverged-fraction, collapse, and
   undefined-adjacency bars. Since F1 the same dump also carries the
   node-spacing and packet-width distributions, which decide §0.1 — one
   measurement, two gates. The one permitted pre-probe module change is
   `TrackStep.cluster_id`.

## 5. Second finalization pass — findings F1–F3

An independent read-through after §1–§4 were written. The seven R-findings and
the four self-corrections above were re-verified against `main` (`7401690`) and
all hold: the bipartite `add_edge(max_node_id, min_node_id)` at
`rwp_graph.py:141`, the `len(p) >= 2` floor at `rwp_graph.py:544`, the
per-timestep `prev_cluster_id` counter in `topology.py:225-261`, `phase_velocity`
telescoping to its endpoints, and `get_track_paths` maximising summed weight.
`reassign_orphans` does truncate its host path — `candidate = [*path[:j + 1], o]`
discards everything east of the splice — so the membership-churn premise is
sound. `waper/tracking/group_track.py` does not exist; the gating is intact.

Two numerical checks were run against §3.3 before the pass concluded:

- **The `n >= 5` floor is not in tension with criterion 1's ≤ 20% diverged
  bar**, as had been suspected. Simulating the 4-parameter WLS with 1 residual
  dof over a Gaussian profile, the diverged fraction stays under 20% out to
  log-energy scatter of 0.5 at every n from 5 to 10. The energy weights
  concentrate on the peak, and the vertex is well determined even at the floor.
- **The vertex-CI bound has real discriminating power**, so §6's
  `"diverged"`-on-a-two-peaked-profile test will pass as written: single peak →
  100% `"gaussian"`; two peaks → 95–97% `"diverged"`; monotone ramp → 100%
  centroid (split between the `a >= 0` and out-of-range branches). The one
  systematic: broad packets under-sampled by the path (weak curvature over the
  node span) divert to `"diverged"` ~60% of the time, which is why F2 matters.

### F1 — the resolution/conditioning squeeze (the load-bearing finding)

§0.1 asked for the dispersion magnitudes to be checked but did not say what
happens if they refuse to close, and the arithmetic turns out to be less
forgiving than the plans assume. `c_g − c_p = 2βk²/(k²+l²)²` scales as ~1/k² for
l → 0, and path nodes alternate crest/trough so **node spacing is a half
wavelength** — a factor-of-2 trap that quarters the predicted gap if missed. At
45°N the stated packet geometry (40–60° wide, 6–8 nodes → Δs ≈ 5.7–12°, zonal
wavenumber 15–31) predicts a gap of **0.03–0.13°/hr** at l = 0 — short of the
0.24°/hr implied by the recorded pair (c_g ≈ 0.76 vs c_p ≈ 1.0) by a factor of
~2 at the most favourable corner of the premise and ~8 at the least, with any
nonzero l widening the shortfall. That recorded gap needs Δs ≈ 16–20° instead.

The consequence is a squeeze, not merely an inconsistency: the geometry that
makes criterion 1 *decidable* (Δs ≳ 15°, hence ≳ 75° packets at n ≥ 6) is the
geometry that *starves* the 4-parameter fit, while the geometry that conditions
the fit well puts the gap below the slope stderr. The window where both hold may
be empty, and nothing in the implementation can move it.

Applied: A §8 step 0 is resequenced into four beats, because F1 made the old
order circular — §0.1's decidability verdict consumes the node spacing that
§0.2's probe measures. §0.1 is now written on paper first (arithmetic, k
convention, holdout, both failure branches, c_g range left parameterised by Δs),
then `TrackStep.cluster_id`, then the probe, then §0.1 *closed* by substituting
the measured Δs and freezing the range. Joy's sign-off moves to that fourth beat
— on numbers rather than on the parameterised form. A §0.1 itself gains the
arithmetic table, the decidability check, and two pre-registered failure
branches (undecidable CI leg → report as undecidable and
judge on the remaining legs; inverted sign → three ranked premise diagnoses, none
of them a reason to switch to B). A §0.2 gains the node-spacing and
packet-width distributions as a load-bearing measurement. A §5 criterion 1 gains
the undecidable escape. A §7 gains risk 6, including the warning against
lengthening the window to shrink stderr — that does not change the predicted gap
and buys over-connection risk in exchange. B §3.2 gains a calibration warning:
its 90° within-timestep extent bar is anchored to the same 40–60° assumption, so
if real packets are as wide as F1 implies, that trigger fires on success cases —
R3's defect reappearing one level down.

### F2 — the velocity weighting mixes two kinds of uncertainty

R4's inverse-variance weighting draws `lon_stderr` from two different notions:
a delta-method *fit* uncertainty for `"gaussian"` steps, a *packet-width*/√n_eff
spread for `"centroid"` steps, differing by a factor of a few in the same
direction as the fit label. Fit method correlates with node count and lifecycle
phase, and the `"diverged"` exclusion is non-random in the same way (per the
simulation above, broad under-sampled profiles are preferentially dropped), so
weighting and censoring can both tilt the slope with lifecycle phase.

Applied: `group_velocity` now returns the unweighted slope over the same
non-diverged steps alongside the weighted one (A §3.6, §4, §6; B §2), and A §5
criterion 1 requires both to be reported, with a material disagreement
dispositioned in the assessment entry. One line of code, and it converts a
silent bias into a visible one.

### F3 — weight-power nomenclature

§3.3 called the `w_i` weight power "amplitude weighting"; `w_i = scalar²` is the
energy. More usefully, the correct weight on a log-transformed ordinate follows
from the noise model — additive noise on `w` gives weight `w_i²` (Guo),
multiplicative gives unweighted OLS — so the default `w_i` is a deliberate
compromise between the two rather than a derived optimum. Applied in A §3.3,
with the exploration bracket restated as `w_i^p`, p ∈ {0, 1, 2}.

### Verdict of this pass

The plans are good to build from. Design A's estimator choice is sound (the
vertex `−b/(2a)` is independent of `d`, so the species term absorbs crest/trough
asymmetry without displacing the center — the reason N ≥ 5 replaces N ≥ 8), the
work order probes the load-bearing bet before building surface area, and the
failure protocol is numeric with a named decider. F1 does not block the work; it
sharpens what the first hour is for and pre-commits the response to the two ways
the case can refuse to answer. **Design B is not a two-week fallback** — its two
§0 debts are design work, so "A fails → switch to B" is not executable inside
this window, and the honest framing is "A, and if it fails we learn why".
