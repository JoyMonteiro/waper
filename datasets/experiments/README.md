# WAPER experiment log

Chronological record of tuning runs, what they showed, and what to try next.
The figures and stdout logs under `datasets/figures/` are the raw artifacts;
this directory is the narrative around them.

## Format

One file per experiment session: `YYYY-MM-DD-<slug>.md`. Each entry contains:

- **Question** — what we set out to learn
- **Setup** — dataset, base config, sweep variable, command run
- **Artifacts** — paths to figures / stdout logs produced
- **Findings** — what the numbers/figures actually show (with values)
- **Decisions** — config changes adopted, defaults nudged
- **Next** — concrete follow-up experiments

Keep entries terse. Numbers > prose. Link to figures; don't re-describe them.

Qualitative judgement on identification/tracking quality goes in **`assessments/`**
at the repo root (one file per working day), not here — including its do-not-retry
register of rejected approaches. Cross-link when a sweep backs an assessment.

## Conventions

- `forecast_bust.nc` (28 timesteps, April 2011) — fast iteration sweep dataset.
- `event_winds_abs_2.nc` (81 timesteps, June–July 1981) — second sweep dataset for cross-validation. Use alongside `forecast_bust.nc` for any new sweep so we don't overfit tuning to one event.
- `event_winds_abs_1.nc` (81 timesteps, June 1980) — qualitative visual-inspection dataset; keep it independent of tuning sweeps.
- `souders_v_{1,2}.nc` — only 3 timesteps each; too short for sweeps, useful for single-frame regression checks.
- `v_winds_300mb_nh_2022_2023.nc` — **empty stub file (239 B)**. Needs re-download via `download_era5.ipynb` before it can be used as a long climatology sweep.
- Parameters of interest (current defaults in `WaperConfig`, `waper/interface/api.py`):
  - `edge_pruning_threshold` (GT) = `3e-5` (effectively off)
  - `node_pruning_threshold` (ST) = caller-specified
  - `penalty_length_scale_km` = `2000`
  - `cluster_max_eps_km` = `3000`, `cluster_xi` = `0.15` (OPTICS)
  - `extrema_threshold` = caller-specified
  - `lat_gate` = `15.0` — latitude gate (deg) for branch resolution: two candidate
    paths that overlap in longitude and lie within this gap are treated as branches
    of the same wave train. **Never swept.**
  - `hull_method` = `per_node` (`per_node` | `convex` | `concave`) — RWP polygon
    construction.
  - `hemisphere` = `north` (`north` | `south`) — sets the stereographic projection
    and pole; all sweep datasets so far are NH.
- Sweep drivers live in `datasets/`: `sensitivity.py`, `gt_sensitivity.py`, `penalty_sensitivity.py`.

## Index

- [2026-03-21 — Audit of pre-existing sweeps + next-step plan](2026-03-21-initial-audit.md)
- [2026-08-13 — §0.2 spine probe (graph-native group tracking)](2026-08-13-spine-probe.md)
- [2026-12-12 — envelope-marker probe, logged (tracking reset Task 0.2)](2026-12-12-envelope-marker-probe.md)
- [2026-12-12 — data audit before Gate G0 (tracking reset Task 0.4)](2026-12-12-data-audit.md)
- [2026-12-12 — Gate G0: envelope-marker probe on untouched data (passes; monogenic stays default)](2026-12-12-gate-g0.md)
- [2026-12-13 — marker relocations: why tracks break, and what could rejoin them (exploration)](2026-12-13-marker-relocations.md)
- [2026-12-23 — the legacy scorecard and Gate G1 (passes on the second run, after hardening S07)](2026-12-23-legacy-scorecard-gate-g1.md)
- [2026-12-23 — the packet tracker and Gate G2 (fails; the monogenic amplitude follows the crests)](2026-12-23-packet-tracker-gate-g2.md)
- [2026-12-24 — the low end of the total band, and removing slow planetary waves (exploration; the filter fails)](2026-12-24-total-band-low-end.md)
- [2026-12-24 — the zoo's noise recalibrated to ERA5; baselines re-run (the zoo is harder for the packet tracker)](2026-12-24-zoo-noise-recalibration.md)
- [2026-12-24 — tilted packets in the zoo; the field n ≥ 4, k ≤ 11 (no field meets the zoo bars)](2026-12-24-hybrid-band-tilted-zoo.md)
- [2026-12-24 — zonal against total-band packets in April 2011 (the zonal field loses short waves south of 45°N, not tilted ones)](2026-12-24-zonal-vs-total-band-april.md)
- [2026-12-24 — weighting v by cos(latitude) (removes the polar packets in April 2011; more false tracks on the zoo)](2026-12-24-cosine-weight.md)
- [2026-12-24 — do Joy's wave packets rank above the rest? A blind test on 12–18 November 2024 (undecided; the tracker splits what Joy reads as one wavetrain)](2026-12-24-november-judgement.md)
- [2026-12-24 — does the crest–trough graph link the peaks Joy reads as one wavetrain? (the fixed rule fails; the links by day look right for all but one group)](2026-12-24-graph-links.md)
- [2026-12-24 — an hourly wavetrain label from graph edges between amplitude peaks (fails on October 2024, 0.71 against 0.8; long ridges are collapsed into one graph point)](2026-12-24-wavetrain-labels.md)
- [2026-12-25 — one gradient threshold as the wavetrain rule (fails on September 2024, 0.68 against 0.8; without clustering the chain breaks inside ridges)](2026-12-25-wavetrain-rule.md)
- [2026-12-25 — can graph, envelope and contours sort out which wavetrain labels need a human? (passes: 2.7% wrong where they agree, 27% where they do not; few joins are confirmed)](2026-12-25-vote-triage.md)
- [2026-12-25 — does the three-vote triage hold on months it has not seen? 60 blind pairs, April–November 2024 (fails: 7 of 30 wrong where the votes agree, 6 of 30 where they do not)](2026-12-25-blind-pairs.md)
- [2026-12-26 — do motion, or a second weaker threshold with memory, improve the wavetrain links? (motion: no; memory: steadier links, not better ones)](2026-12-26-link-memory-and-motion.md)
- [2026-12-26 — do the tracks move with the wave energy or with ridges and troughs? (in between: 9 m/s against 12 and 7; monogenic follows ridges, zonal the energy)](2026-12-26-energy-speed.md)
- [2026-12-26 — can one energy rule carry a packet across a handover? (no: 9% of joins right on synthetic waves; a downstream patch at 20–25 m/s is real, but the old packet lives on)](2026-12-26-energy-handover.md)
- [2026-12-26 — does energy smoothed over one wavelength give one patch per wavetrain? (no: 38 of 42 joins right but 74 of 140 wrong; as a filter on the links it looks useful, post hoc)](2026-12-26-wavelength-smoothing.md)
- [2026-12-26 — does the smoothed-energy patch make a weaker link threshold worth using? (stopped before any day was tracked; no result)](2026-12-26-patch-link-test.md)
- [2026-12-26 — can every ridge and trough maximum be followed hour by hour? (single maxima: median 3 h; motion vectors help across gaps, not hour to hour)](2026-12-26-follow-extrema.md)
- [2026-12-26 — can whole ridges and troughs be followed, where single maxima could not? (yes, 56% of hours in day-long tracks with no gaps bridged, against 29%; vectors do not help; bridging gaps of more than an hour or two is chance)](2026-12-26-follow-regions.md)
- [2026-12-26 — do links between ridge and trough tracks give one wavetrain per packet? (no single threshold: a long wave needs 0.016 m/s per km or less, two packets with a half-deep valley need 0.032; flicker and handover work without noise)](2026-12-26-region-wavetrains.md)
- [2026-12-26 — is linking envelopes by overlap, with many candidate tracks, more reliable than linking peaks by position? (one-to-one overlap: fewer surplus tracks, 40 against 95, and three marks missed narrowly; many candidates do not beat it)](2026-12-26-candidate-tracks.md)
- [2026-12-26 — does overlap linking make the monogenic envelope usable, and can a higher level mend what still breaks? (better, but no: IDF1 0.73 to 0.77 and its tracks move with ridges and troughs; overlap records too few connections between pieces)](2026-12-26-overlap-monogenic.md)
- [2026-12-27 — why do tracks break in hourly data, when the energy has hardly moved? (the envelopes stay, 96% overlap; the pieces they are cut into change 2.6 to 3.5 times a day)](2026-12-27-hour-to-hour.md)
- [2026-12-27 — where should each envelope be cut? (14 m/s leaves one belt around the hemisphere; most separate regions at 20 m/s for the zonal and 24 for the monogenic envelope, December 2013)](2026-12-27-envelope-thresholds.md)
