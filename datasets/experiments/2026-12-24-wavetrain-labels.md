# 2026-12-24 — an hourly wavetrain label from graph edges between amplitude peaks

## Question

`2026-12-24-graph-links.md` suggested a wavetrain label that changes with time. Joy, of the map of 13 November 2024, 15Z: *"4 looks fine, not 7"*, i.e.
4 is part of the long train then and 7 is not. The graph joined both. What is wrong with the 4–7 edges, and does a rule without them reproduce
Joy's reading in a week it was not made on?

## What the November week gave (post hoc)

- The guess that the 4–7 edges jump over a crest is wrong: v changes sign once along nearly all of them (15 of 16).
- They are long and cross many latitudes: medians 3400 km and 19°, against 1700–3300 km and 1–9° for the accepted neighbours (2–3, 3–4, 3–8, 7–8, 8–9,
  2–9, 9–13, 4–5).
- Limits of 45° of longitude (half a wave of zonal wavenumber 4) and 15° of latitude (WAPER's `lat_gate`) remove them on 13 November. Four
  variants were looked at (neither, each, both); both together were closest to Joy.

| 12Z | rule below, November | Joy |
|---|---|---|
| 13 | 2-3-4, 5, 7 | 2-3-4-8 one train, 7 not (map of 15Z) |
| 15 | 2-7-8-9, 4-5, 10, 11 | 2-3-7-8 with 9 joining; 4-5; 10-11 |
| 18 | 2-9-13, 5, 15 | 9 and 13 joined later; 15 |

Still wrong or unexplained: 10–11 is never joined; 5 is joined to 2 on 16–17 November; 8 drops off on 16 November.

## The rule, frozen before the new week was tracked (`scripts/wavetrain_labels.py`)

1. Graph edges as in `wavetrain_edges.py` (edge threshold 0.02 m/s per km, node threshold 20 m/s, every 3 h) count if the ends are at most 45° of longitude
   and 15° of latitude apart.
2. Two peaks are linked at a time if such an edge joins their basins in at least half of the steps within 12 h of it at which both exist.
3. A wavetrain is a set of peaks connected by links at that time.

## The test, written before the new week was tracked

- **Week:** 12–18 October 2024, the same calendar days again, not chosen by looking. December is avoided because it is a candidate for the holdout.
- **Peaks:** total-band tracks of 24 h or more, numbered by start time.
- **Reading:** Joy groups the numbers on the maps of 13, 15 and 17 October, 12Z, with the movie for context, before seeing any label. A number Joy does not group
  counts as standing alone; one called unsure is left out.
- **Score:** over all pairs of peaks at the three times, the mean of the share of Joy's same-train pairs that the rule joins and the share of the other
  pairs that it keeps apart.
- **Supported** if the score is at least 0.8 and higher than that of joining peaks across valleys shallower than 30% (the best valley depth in November, same 12 h
  rule). Beside it: the rule without the two limits.
- **Cannot decide** if Joy's reading has fewer than 5 same-train pairs or fewer than 5 other pairs.
- The labels are computed only after Joy has answered.

## Artifacts

`JUDGE_MONTH=2024-10 PYTHONPATH=.:scripts python scripts/november_judgement.py track|movie OUTDIR`; output in
`datasets/figures/2026-12-24-october/` (git-ignored): `judge.mp4` and `oct13.png`, `oct15.png`, `oct17.png` (its frames at 12Z), sent to Joy.
November: `scripts/wavetrain_edges.py` and `scripts/wavetrain_labels.py` on `datasets/figures/2026-12-24-november/`.

## Findings

18 peaks of 24 h or more, of 24 tracks; 7, 7 and 10 of them at the three times.

**Joy's reading, 25 December 2026, written here before any October edge or label was computed.** Given on maps redrawn without track lines
(`scripts/fig_wavetrain_dots.py`; same peaks, times and field), because the dots were hard to see in the first ones:

| 12Z | Joy |
|---|---|
| 13 October | 3, 6, 4-5-1-7-2 |
| 15 October | 7-9, 4-6-1, 10 (8 not mentioned: stands alone by the rule above) |
| 17 October | 11-7-14-17, 12-9, 15, 13-6, 16 |

22 same-train pairs and 65 others, so the test can decide.

### The frozen rule fails (scores, 25 December 2026, `scripts/score_wavetrains.py`)

| Rule | Same-train pairs joined | Other pairs kept apart | Score (needed 0.8) |
|---|---|---|---|
| frozen | 10 of 22 | 63 of 65 | 0.71 |
| without the two limits | 15 of 22 | 43 of 65 | 0.67 |
| valley shallower than 30% | 22 of 22 | 11 of 65 | 0.58 |

| 12Z | Joy | frozen rule |
|---|---|---|
| 13 October | 1-2-4-5-7, 3, 6 | 1-4-5-7, 2, 3, 6 |
| 15 October | 1-4-6, 7-9, 8, 10 | 4-6, 1, 7-9, 8, 10 |
| 17 October | 7-11-14-17, 9-12, 6-13, 15, 16 | 9-12-17, 6-13, 7, 11, 14, 15, 16 |

It beats both comparisons but misses the bar, so it is not supported. Half of the 12 missed pairs are the one train 7-11-14-17.

### Why 7-11-14-17 is missed: a long ridge is one point (post hoc, `scripts/probe_region_split.py`)

- **Joy:** *"we had this issue previously as well -- two extrema in a large meridionally oriented connected region which never get separated into
  distinct regions. this makes both part of the same region, and thus the largest gets assigned"*. That is what happens here.
- On 17 October, 12Z, 31 maxima in the ridge from Iberia to the Arctic form one cluster, drawn at its strongest point (352°E 68°N, 58 m/s). The trough next to
  peak 7 is at 350°E 46°N (−48 m/s). The edge between them has almost no longitude difference, so the pruning drops it as vertical
  (`min_longitude_separation` 6°, `max_aspect_ratio` 1.5) and peak 7 has no node. `lat_gate` plays no part: with 90° the links are the same.
- Mechanism: DBSCAN runs with one sample per cluster and a radius of 3000 km, so it chains every extremum to the next one along the region.
- It is not rare: a cluster spans more than 15° of latitude (extrema of 20 m/s or more) in all 27 steps looked at; the median of the widest is 43°.

Same rule, other clustering radius; two values, not tuned, seen after the score:

| Radius | 7–11 | 7–14 | 14–17 | Same joined | Others kept apart | Score |
|---|---|---|---|---|---|---|
| 3000 km (default) | 4/9 steps | 0/9 | 0/5 | 10 of 22 | 63 of 65 | 0.71 |
| 1000 km | 8/9 | 7/9 | 2/5 | 20 of 22 | 37 of 65 | 0.74 |
| 1 km (every extremum a node) | 9/9 | 6/9 | 3/5 | 15 of 22 | 54 of 65 | 0.76 |

Splitting the ridge brings the links back, but does not reach 0.8: 12–17 then ties the train to 9-12, and at 1000 km to 6-13 and 15 as well.

### Unexplained or separate

- 6 to 1 on 15 October runs through a peak that lives less than 24 h and so has no number (one step inspected). The rule only sees direct edges between numbered peaks.
- 2 on 13 October: its link to 4 holds in 2 of 8 steps (4 of 8 at 1000 km).
- 12–17 is linked in 5 of 5 steps, though Joy keeps them apart.
- November's 10–11 has another cause: v in the basin of 11 hardly passes 20 m/s (extremes −23 to 20 m/s, every 6 h), so splitting regions cannot help there.

### Which parts of the rule earn their place (post hoc, `scripts/simpler_wavetrain_rules.py`)

Asked by Joy after the result: *"we want to keep the criteria simple enough to make sense, and not a complicated set of rules no one will trust
(community needs to know what is coming out of the code). I'm fine with losing some links in the graph, but the tradeoff is what matters"*.
Pairs joined at the three October times; Joy joins 22 and keeps 65 apart.

| Rule | Right | Wrong |
|---|---|---|
| all three parts (frozen) | 10 | 2 |
| **no time window: an edge at that hour, within 45° of longitude and 15° of latitude** | 14 | 2 |
| no window, longitude limit only | 14 | 7 |
| no window, latitude limit only | 15 | 22 |
| an edge at that hour, nothing else | 15 | 27 |
| all parts, ridges split at 1000 km | 20 | 28 |
| all parts, every extremum a node | 15 | 11 |

- Both limits earn their place while the gradient threshold stays at 0.02 (see the next section); the time window and splitting the ridges do not. The gain of 4 pairs without the window is a single link (2 to 4 on 13 October), so
  read it as "no worse", not "better".
- The window buys steadiness only. Without it 66% of joined pairs are still joined 3 h later, in both weeks; with it 89% (October) and 93% (November).

### One gradient threshold in place of both distance limits (post hoc, `scripts/gradient_wavetrain_rule.py`)

Joy: *"we had a gradient rule that we used instead of longitude -- that did not work well enough?"* It was on throughout, at 0.02 m/s per km (the March 2026 operating
point); the two distance limits were added on top without first trying a higher threshold. Links at the hour itself, no window:

| Gradient of the edge, m/s per km | Right, of 22 | Wrong, of 65 |
|---|---|---|
| 0.020 and 0.025 | 15 | 27 |
| 0.030 | 14 | 4 |
| 0.035 | 10 | 0 |
| 0.020 with both distance limits | 14 | 2 |

So one threshold does nearly what the two limits do. The edge weight already divides by distance and multiplies by the zonal fraction, so it penalises long and steep
edges by construction. It is sharp: 0.025 to 0.030 takes the wrong pairs from 27 to 4.

### Merging candidate tracks later (post hoc, `scripts/merge_candidate_tracks.py`)

Joy points to Valsangkar et al. (2019, IEEE TVCG 25(3), 1460–1473, doi not checked): make many candidate tracks, merge them later. Theirs, sections 2.3–2.4: raw tracks from optical
flow between cyclonic regions; single-link clusters of the tracks in a moving window (54 h), by the distance between tracks; clusters of consecutive windows are
joined if a raw track runs through both; one representative track is reported. The threshold is set at the knee of the number of tracks.

Ours, not theirs: the similarity. Tracks of one cyclone lie close together; peaks of one wavetrain are thousands of km apart. So here two peak tracks are similar if the
gradient between a ridge of one and a trough of the other, averaged over the window (0 when there is no edge), is high.

| Window | Threshold | Right | Wrong | Still joined 3 h later (Oct, Nov) |
|---|---|---|---|---|
| one step | 0.030 | 14 | 4 | 70%, 66% |
| ±12 h | 0.030 | 9 | 4 | 84%, 85% |
| ±24 h | 0.020 | 14 | 7 | 94%, 89% |
| ±24 h | 0.025 | 14 | 7 | 91%, 88% |

- ±24 h is steady, and unchanged between 0.020 and 0.025, for 3 more wrong pairs. Three maps cannot separate 4 from 7 wrong pairs.
- No knee: the mean number of groups rises steadily with the threshold (±24 h, October: 1.8 at 0.005 to 7.3 at 0.040). Their way of setting the threshold does not carry over as it is.
- The candidates here are not yet over-complete: peaks that live less than 24 h are left out, and long ridges are one point.

### Splitting long regions hard, then merging by gradient (post hoc, `scripts/split_then_merge.py`)

Joy: *"can we use more agressive clustering with this new grouping idea so split those meridionally elongated regions?"* Yes. Stage 1 groups the extrema of a region over a
shorter distance; stage 2 merges peaks by the gradient between them, one threshold, no limit on longitude or latitude. Every 6 h. Best threshold per row:

| Extrema of a region are one point if | Regions over 15° of latitude | At the hour: right/wrong | ±24 h mean: right/wrong | 7-11-14-17 |
|---|---|---|---|---|
| within 3000 km of the next (default) | 39% | 14/4 at 0.030 | 17/11 at 0.020 | no |
| within 1000 km | 1% | 20/10 at 0.025 | 15/7 at 0.025 | yes |
| within 500 km | 0% | 20/10 at 0.020 | 19/7 at 0.025 | yes |
| never (no clustering) | 0% | 20/10 at 0.020 | 19/12 at 0.020 | yes |
| group no longer than 2000–4000 km | 0–10% | 12/10 to 22/14 | 17/25 to 22/39 | yes at the hour |

- The train 7-11-14-17 comes back complete and alone in the split versions. 6 more right pairs, 6 more wrong ones at the hour: 1 goes with 7-9 instead of 4-6, and 9-12, 6-13 and 15 are fused.
- **No clustering does as well as 500–1000 km**, and removes the clustering distance and the dip penalty from the graph. At the hour its wrong pairs stay at 10–12 for
  thresholds of 0.015 to 0.030; with the default clustering they go from 4 to 27 between 0.030 and 0.025.
- A cap on the length of a group is worse: it cuts ridges at arbitrary places.
- With peaks that live less than 24 h in the chain, 1 also joins 4-6, but through 7-9: 22/14.
- 7 groupings, 6 thresholds and 4 ways of averaging were scored on the same three maps, so the best cells are flattered. Checked: the graph equals WAPER's own at 3000 km on one step.

## Decisions

- Joy: criteria stay few and explainable; missed links are acceptable, the trade-off against wrong ones decides.
- No default changed. The October week has now been used and cannot test a next rule.

## Next

Proposed, not adopted: *every ridge and trough maximum of 20 m/s or more is a point; two packets are in the same wavetrain when the wind changes by at least 0.02 m/s per km between
a ridge of one and a trough of the other.* No clustering, no distance limits. At the hour or averaged over ±24 h: open. It would be a graph for the wavetrain label only; the
identification defaults stay. To be frozen and tested on a week that Joy reads first.

It differs from Design B (union graph, not to be built): there a packet is a connected component through all time, which was expected to grow into one giant component; here
groups are formed at an hour or inside a window, and merges and splits stay visible.
