# Identification & tracking assessments

Joy's running judgement on how well WAPER's **identification** and **tracking**
actually perform, read off the figure outputs and metrics.

This is the *judgement* track. `datasets/experiments/` is the *quantitative* track —
"we swept GT from 0.015 to 0.03, here are the tables." The two are complementary and
cross-link, but they are deliberately separate: sweep entries follow a strict
"numbers > prose" rule, and the reasoning captured here is exactly the prose that
rule discourages.

**Why this exists:** these assessments were being made in conversation and lost at
every restart, which meant re-proposing approaches that had already been examined and
rejected. The **Do-not-retry register** below is the point of the whole directory.

## Format

One file per working day: `YYYY-MM-DD.md`. Sections:

- **Verdict** — one line. Where identification/tracking stands today.
- **Wins** — what demonstrably improved. Cite the figure or metric and its path.
- **Open problems** — what is still wrong. Cite evidence; note whether it is a
  *tuning* problem (a threshold can fix it) or a *structural* one (the algorithm
  cannot express the answer). That distinction has already cost us once.
- **Ruled out** — approaches examined and rejected today, each with the reason.
  Every item here must also be promoted to the register below.
- **Next** — what to look at next.

Only record an assessment that was actually made. If a day's work produced no
judgement on identification or tracking quality, write no entry — an empty day is
information too. Where an entry carries forward a conclusion from an earlier session
rather than a fresh look, say so and cite the source.

## Do-not-retry register

Approaches that have been examined and rejected, with the reason. **Read this before
proposing a fix to tracking continuity or RWP over-extension.** Promote every "Ruled
out" item here so nobody has to read the full daily history to avoid a known dead end.

| Approach | Rejected | Why |
|---|---|---|
| Tuning `footprint_fraction` / `min_split_iou` / `max_recover_steps` to make a feature track follow a packet eastward | 2026-06-19 | **Structural, not tuning.** A feature track follows *phase*; the eastward march is the envelope moving at *group* velocity, carried by a succession of distinct troughs with no footprint lineage between them. No threshold can bridge that. See [2026-08-07](2026-08-07.md) §Ruled out. |
| Approach 2 of the envelope-segmentation proposal (split the RWP polygon post-hoc on a 1-D zonal energy profile) | 2026-06 | Architecturally backward — the polygon is a *derived* output of `get_ranked_paths`. Splitting it means reverse-engineering which nodes belong to which fragment and severing edges anyway, i.e. undoing work already done. Segment at the graph level instead. See `envelope_segmentation_proposal.md`. |
| Full graph-watershed segmentation (find envelope maxima per component, locate valleys, cut) | 2026-06 | Correct in principle but needs a post-hoc walk over assembled paths. Greedy merging happens edge-by-edge, and an edge-level pruning step already exists, so the simpler variant belongs there. See `envelope_segmentation_proposal.md`. *Scope (clarified 2026-11-14):* rejected as a post-hoc walk over assembled paths only. The tracking reset's C6 applies the cut at the edge-pruning stage, which is where this row says it belongs. |
| Thresholding the Zimin envelope in 2-D to define RWP extent | 2026-06 | The 1-D Hilbert transform fractures meridionally tilted packets across rigid latitude bands. The envelope is usable as a *node-sampled weight*, not as a spatial boundary. *Scope (clarified 2026-11-14):* still rejected. The tracking reset never derives extent from an envelope: maxima of a smoothed amplitude field place packet markers, their basins only label graph nodes, and extent is the union of per-node graph footprints. |
| Using the footprint-overlap tracking graph as packet identity, or tuning its gates to stop welding | 2026-11-14 | **Structural.** The linked objects (`get_ranked_paths` output) flip between 2 and 13 nodes from hour to hour, so every gate trades welds for fragments. See [2026-11-14](2026-11-14.md) and `tracking_reset_plan.md` §2.2. |
| Estimating group velocity from a fitted amplitude profile along a single timestep's path (Design A §3.3) | 2026-11-14 | The de-welded packet has a median of 2 nodes; 7.7% of steps can support the fit. See the 2026-08-13 spine-probe log (de-welded addendum). |
| Judging a tracking design on the April 2011 "purple reaches 40°E" goal | 2026-11-14 | The target was a goal, not a measurement, and one case cannot be tuning set, acceptance test and gate at once. See [2026-08-13](2026-08-13.md) §0 and [2026-11-14](2026-11-14.md). |

## Index

- [2026-08-07](2026-08-07.md) — baseline carry-forward: what we believe entering this log
- [2026-08-13](2026-08-13.md) — §0.1 pre-registration for graph-native group tracking (no
  fresh identification/tracking judgement; dispersion arithmetic, decidability check,
  failure branches, named holdout); **plus** the spine-probe review — the spine welds rather
  than breaks, and the de-welded packet is a single crest–trough pair, so Design A's Task 4 is
  not executable as written
- [2026-11-14](2026-11-14.md) — tracking reset: RWP tracking is structurally broken (unstable
  detector, scale-free link criterion, phase objects for group identity); envelope-marker probe
  shows no welding and group-velocity motion; monogenic envelope fixes axis tilt. Recorded
  2026-12-12
- [2026-12-23](2026-12-23.md) — gate record: the packet tracker fails G2, mostly because the monogenic
  amplitude dips between crests (no judgement by Joy yet)
- [2026-12-24](2026-12-24.md) — Joy on six April 2011 packets: 10, 12, 17 reasonable (the zonal field loses or shortens them),
  18, 19, 20 least like RWPs (the total band tracks them);
  November 2024: the total band splits what Joy reads as one wavetrain into several tracks
- [2026-12-25](2026-12-25.md) — Joy groups the peaks of October 2024 into wavetrains; the graph label misses part of them because a long
  meridional ridge is one graph point (a known problem)
- [2026-12-26](2026-12-26.md) — Joy judges 60 blind pairs on 16 new days; the 0.030 label misses 9 of the 13 joins
- [2026-12-27](2026-12-27.md) — Joy keeps both envelopes until 2-3 years of data are seen, and is wary of the envelope along latitude
  circles, which Souders et al. discarded; winter 2013/14 is downloaded at full resolution
