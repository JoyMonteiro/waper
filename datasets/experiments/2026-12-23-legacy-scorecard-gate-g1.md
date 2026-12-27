# 2026-12-23 — the legacy scorecard and Gate G1

> Zoo and metamorphic numbers here are from before the zoo's noise was recalibrated on 2026-12-24
> (`2026-12-24-zoo-noise-recalibration.md`). The scorecards they describe are at commit `9244413`.

## Question

Plan §7, Phase 1 and Gate G1: does the synthetic benchmark fail the tracker we know is broken, and
by how much does that tracker miss the bars of plan §6?

## Setup

- Scenes: S01–S35 (99 variants) and the zoo, frozen in `benchmarks/scenarios.yaml`; 2.5° and 6 h
  unless a scene says otherwise. A packet is scored where its true amplitude is above 24 m/s
  (detection level 20 m/s, ±20% not scored; 6 m/s for S12).
- Tracker: `Waper.identify_rwps` + `track_rwps`, unmodified, `WaperConfig` defaults over 20–80°N.
  A track is a path of the pruned tracking graph.
- G1, as committed in `benchmarks/bars.py` (`3687c08`) before the first run: a non-zero weld rate
  in at least one variant of S13 **and** non-zero fragmentation in at least one variant of S07.
- Check on the benchmark itself: a tracker that returns the truth passes every bar
  (`tests/evaluation/test_run.py::test_every_bar_can_be_met`).
- Commands: `python -m benchmarks.run --suite {synthetic --sealed-zoo, metamorphic, real-dev}`,
  and `--config datasets/configs/visualize_operating_point.yaml`.

## Artifacts

- `benchmarks/baselines/legacy{,-visualize,-metamorphic,-real-dev}.{json,md}`: after the longitude
  fix (run on `5ec3cdf`). The numbers in Findings 1–5 are from before it: the same files at commit
  `7ae79a3` (run on `f39ccb0`).
- `benchmarks/results/2026-12-23-legacy-synthetic-run1.{json,md}`: the first run, which did not pass
- `datasets/figures/2026-12-23-legacy-scorecard/g1_scenes.png` (`scripts/plot_benchmark_tracks.py`)
- `datasets/figures/2026-12-23-synthetic-catalogue/` (`scripts/plot_synthetic_catalogue.py`)

## Findings

**G1 passes, on the second run.** On the first run the legacy tracker had welds on S13 but no
fragmentation on S07 at any depth. S07 was too easy, for a reason in the scene and not in the
tracker: I had staggered the dips so that only every third crest was down at a time, which always
left two *neighbouring* crests above 20 m/s, and one neighbouring pair is all a path needs. As the plan
prescribes, S07 was hardened before going on. Each crest now dips on its own, still with at most
half the visible crests down at any step. The realisations were chosen from the truth alone, and
the change was committed (`2b089e5`) before it was scored.
The same commit fixed two faults of the harness that the first run exposed: southern scenes were run
with the northern configuration (S33 crashed), and `span_rate` was empty for objects lying on one
grid row. Neither enters G1.

| S07 | no flicker | depth 0.4 | depth 0.6 | depth 0.8 |
|---|---|---|---|---|
| surplus tracks for one packet, three realisations | 0 | 0, 0, 0 | 2, 2, 2 | 3, 3, 1 |

**1. The legacy tracker breaks when a packet has fewer than two neighbouring crests above 20 m/s
for a single step (mechanism).** Identification needs a ridge and a trough to make a path, and
tracking has no memory across a step without one. S01 is the clean case: a steady 35 m/s packet
whose envelope halves in 25° of longitude. Whenever a crest passes the packet centre, its
neighbours are 26° away and at 17 m/s, so one crest is left and there is no path. That happens
every 30 h, and the packet becomes 7 tracks. In S02, where the crest stays at the centre, the
packet is never found. The wider packet of S07 without flicker always has two and is one track.

**2. It welds two packets on one waveguide into one object (mechanism).** At a separation of 1.5
packet widths and at all four valley depths (25–90%), no object is matched to a packet: there is
never more than one object, a path of 3 crests reaching into both packets, centred in the gap. At 3 widths and a valley of 75% or more the two
are kept apart, but in 5 tracks each.

**3. On random scenes it misses two of the three zoo bars.**

| | packets | IDF1 (bar ≥ 0.85) | track POD (≥ 0.90) | track FAR (≤ 0.20) | surplus tracks | weld rate |
|---|---|---|---|---|---|---|
| development seeds 0–99 | 314 | 0.61 | 0.56 | 0.01 | 114 | 0.12 |
| sealed seeds 100–199, pooled | 283 | 0.63 | 0.57 | 0.03 | 93 | 0.09 |

It rarely invents packets. It loses and breaks them. Over all judged scenes it passes 21 of 55 (22 with
the bars as they stood before the G1 decision below).

With the settings of `visualize_operating_point.yaml` (an edge threshold of 0.02 instead of 3e-5 and a
penalty length of 4000 km instead of 2000 km) the development zoo gives IDF1 0.66, track POD 0.60, 127
surplus tracks and a weld rate of 0.02, and 23 of 55 scenes pass (24 before). Fewer welds, slightly more breaks: S07
and S01–S02 are unchanged. The sealed seeds were not scored with it.

**4. It is not invariant to changes that leave the physics alone** (bar: worst agreement ≥ 0.95).

| property | mean | worst |
|---|---|---|
| M1, 1 m/s noise | 0.83 | 0.54 |
| M2, 1 h → 3 h, 6 h | 0.88 | 0.56 |
| M3, 1.25° → 2.5° | 0.92 | 0.72 |
| M4, rotation in longitude | 0.90 | 0.57 |
| M5 reversal, M7 scaling, M8 mirror | 1.00 | 0.99 |
| M6, middle half only | 0.99 | 0.88 |

**5. On real data (development windows, hourly, 1°, no truth needed) the same signs appear.** A step
is a jump if it is faster than 60 m/s, above any published group speed.

| window | tracks | longest track | steps that are jumps |
|---|---|---|---|
| 12–18 April 2011 (168 h) | 8 | 163 h | 61% |
| 10–19 January 2024 (240 h) | 7 | 239 h | 73% |

In each window one track lasts (nearly) the whole window, and most hourly steps are faster than a
packet can travel. The bar of §6 for real data is 2% of steps.

**6. A defect in identification, found through S31 (measured, not fixed).** `add_maxima_data` and
`add_minima_data` (`waper/identification/max_min.py`) build the mesh with
`np.linspace(0, 360, n)`. That puts the last column on top of the first, at 0°. Two consequences,
checked by moving one ridge through every column at 1° and 2.5°: longitudes are too far east by an
error that grows from 0 at 0° to a full grid cell at the last column, and an extremum in the last
column is lost. It may explain part of the M4 result; how much was not tested.

**What this does not show.** All numbers but those in 5 are for idealised packets. Whether real packets
are as compact as S01, and so how often finding 1 bites on real data, was not measured. Amplitude,
size and spacing of the scenes are choices, so the 21 of 55 is a reference for the next tracker and
not a success rate for real data.

## Decisions

- `benchmarks/baselines/legacy.json` is the reference that Gate G2 is compared with.
- The sealed zoo was used once, pooled, for Phase 1.
- Choices the plan left open, all made before the tracker was scored except the S07 change above:
  - half-width is where the envelope halves; truth time of a merge or split is when the summed
    envelopes lose or gain a valley between the two centres;
  - S21 is S20 reversed in time *and* mirrored in longitude, so it still travels east;
  - S20 and S21 have a slow extra decay, because dispersion alone takes more than ten days to
    halve the packet;
  - the red noise is flat up to wavenumber 5, since noise red from wavenumber 1 has nothing at packet scale;
  - speed errors are relative to at least 10 m/s, so that S05 (c_g = 0) has a finite bar;
  - tracks inside a packet too weak to be scored count neither for nor against;
  - `span_rate` (one object holding two or more packet centres) is reported beside the plan's weld
    rate and plays no part in G1.
- The ad hoc fields in `tests/conftest.py` were kept: they are tuned to the thresholds they test.

### Gate G1 decision (2026-12-23)

**Joy passed G1 and decided that the S13 and S16 bars also require both packets to be found.** The
decision reached this session through another Claude session working for Joy, not from Joy directly.

- Why: the weld rate counts tracks that move from one packet to another, so one object sitting
  between two packets does not count. `S13/sep_2_valley_50` passed with a recall of 0.03.
- "Found" is the criterion the other bars already use, and was my choice: every packet is matched by
  some track in at least one scored step (`n_missed` = 0). A match is a track centre within the
  packet's half-width in longitude and 15° in latitude.
- It is a weak criterion, since one step is enough. `S13/sep_2_valley_90`, `sep_3_valley_75` and
  `sep_3_valley_90` still pass, with recall 0.30–0.61 and each packet in 5 tracks. Asking for one
  track over at least half of each packet's steps (the plan's track POD) would fail them too, but
  would also turn S13 into a fragmentation test.
- Re-scoring: S13 and S16 were run again with both configurations and gave the stored metrics
  exactly. One verdict changed, `S13/sep_2_valley_50`: 22 → 21 of 55 with the defaults, 24 → 23
  with the `visualize` settings. S16 already missed its bar with the defaults (weld rate 0.60) and
  still passes with the `visualize` settings. G1 itself does not use the bars and is unaffected.
- The sealed zoo was not run again.

### Bars for S19 and S29, and the longitude fix (2026-12-23)

**The fix makes the legacy tracker slightly better and closer to rotation-invariant. G1 still
holds.** Joy decided both points (relayed as above): S19 gets the zoo bars for each seed, S29 the bar
of S01, and the defect of finding 6 is fixed before Phase 2.

The mesh now has the field's own longitudes, and an extra cell per row joins the last column to the first
(`5ec3cdf`). The join is needed: with the true longitudes alone, a region crossing 0° would be cut
in two. A ridge is now found in every column with no longitude error at 1° and 2.5°. Regional
fields had been stretched around the globe (a ridge at 40° was put at 160°); they no longer are.

| step | defaults | `visualize` settings |
|---|---|---|
| after the S13 and S16 bars | 21 of 55 | 23 of 55 |
| S19 and S29 judged, old identification | 21 of 59 | 23 of 59 |
| longitude fix | 22 of 59 | 24 of 59 |

The scene gained is `S31/prime_meridian`, which now scores as its interior twin.

| defaults | before | after |
|---|---|---|
| zoo development seeds: IDF1 | 0.613 | 0.631 |
| track POD | 0.560 | 0.583 |
| track FAR | 0.011 | 0.008 |
| surplus tracks | 114 | 103 |
| packets never found, of 314 | 45 | 50 |
| weld rate | 0.119 | 0.121 |
| M4 rotation, mean / worst (bar 0.95) | 0.90 / 0.57 | 0.99 / 0.89 |
| April 2011: tracks, steps that are jumps | 8, 61% | 15, 61% |
| January 2024: tracks, steps that are jumps | 7, 73% | 10, 72% |

- S07 fragmentation and every S13 weld rate are unchanged, so G1 holds as before.
- *Unexplained:* M4 still misses its bar. The contour and the centroids use a second mesh
  (`WaperSingleTimestepData.vtk_data`), which is still open at 0°. Closing it in a trial repaired
  S14 and S19 but lowered zoo seed 1 from 1.00 to 0.79, so it is not the whole cause. That mesh was
  not changed.
- The sealed zoo was not run again. Its legacy score (IDF1 0.63, POD 0.57, FAR 0.03) is from before
  the fix.

## Next

Phase 2 (packet tracker, Gate G2), which Joy asked for on 2026-12-23.
