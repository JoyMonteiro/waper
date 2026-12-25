# 2026-12-25 — one gradient threshold as the wavetrain rule: a test on September 2024

## Question

Does a rule of one sentence, chosen on October 2024, reproduce Joy's grouping of peaks into wavetrains in a week it was not chosen on?
Background: `2026-12-24-wavetrain-labels.md`.

## The rule, frozen before the week was tracked (`scripts/wavetrain_rule.py`)

*Every ridge and trough maximum of 20 m/s or more is a point. Two packets are in the same wavetrain when the wind changes by at least 0.02 m/s per km between a
ridge of one and a trough of the other.*

- A wavetrain is a set of packets connected in this way at that hour. No averaging in time, no clustering of extrema, no limit on longitude or latitude.
- "Changes by" is WAPER's edge weight: the difference in v over the distance, times the zonal fraction of the direction. WAPER's edges join a ridge to a trough
  across the zero line of v and leave out near-vertical ones (`min_longitude_separation` 6°, `max_aspect_ratio` 1.5).
- Packets are total-band tracks of 24 h or more. A point belongs to the packet in whose basin it lies.

On October, where it was chosen, it joins 20 of Joy's 22 pairs and wrongly joins 10 of 65: score 0.88. That is flattered by the choice.

## The test, written before the week was tracked

- **Week:** 12–18 September 2024, the same calendar days again, not chosen by looking.
- **Reading:** Joy groups the numbered dots on maps of 13, 15 and 17 September, 12Z (`scripts/fig_wavetrain_dots.py`), before any label is computed. A dot Joy does
  not mention stands alone; one called unsure is left out.
- **Score:** over all pairs at the three hours, the mean of the share of Joy's same-train pairs that the rule joins and the share of the other pairs that it keeps apart.
- **Supported** if the score is at least 0.8 and higher than that of the same rule with WAPER's own clustering of the extrema (3000 km) at 0.030 m/s per km, its best on October (0.79 there).
- **Cannot decide** with fewer than 5 same-train pairs or fewer than 5 others.
- Right and wrong joins are reported side by side, whatever the score.

## Artifacts

`JUDGE_MONTH=2024-09`, output in `datasets/figures/2026-12-25-september/` (git-ignored): `november_judgement.py track`, then `fig_wavetrain_dots.py`.

## Findings

**Joy's reading, written here before any September edge or label was computed:** *"13 -- 7-3-9, 8, 6, 15 -- 12-7-11,3, 10 17 -- 14-12, 16,7, 115,13"*. "115" is read as 15, and
commas as separate groups. 7 same-train pairs and 28 others, so the test can decide, though 7 is few.

### The rule fails: 0.68 against 0.8, and below the comparison (`scripts/wavetrain_rule.py`)

| 12Z | Joy | frozen rule | WAPER's clustering at 0.030 |
|---|---|---|---|
| 13 September | 3-7-9, 6, 8 | 3-9, 6, 7, 8 | 3-7-9, 6, 8 |
| 15 September | 7-11-12, 3, 10 | 3-7-11, 10, 12 | 3, 7, 10, 11, 12 |
| 17 September | 12-14, 7, 13, 15, 16 | 12-14, 7, 13, 15, 16 | 12-14, 7, 13, 15, 16 |
| Right, of 7 | | 3 | 4 |
| Wrong, of 28 | | 2 | 0 |
| Score | | 0.68 | 0.79 |

The comparison was also fixed on October, so September is out of sample for it too. It is still just under the bar, and it was not the rule under test: no rule has passed.

### Why: without clustering a chain breaks inside a ridge (post hoc, `scripts/wavetrain_gaps.py`)

- For every pair of Joy's that the rule misses, in both weeks, the graph without clustering has no path at any gradient, even through points outside the numbered packets.
- Edges only join a ridge to a trough. When a ridge is several points, the one linked to the trough on its west and the one linked to the trough on its east are not
  linked to each other, so the chain ends there. With clustering they are one point. This reading fits the missing paths; it was not checked ridge by ridge.
- So splitting long ridges mends north–south merging and breaks the east–west chain. October showed the first, September the second.

Both weeks together (thresholds as fixed; October is the week they were chosen on):

| Rule | Right, of 29 | Wrong, of 93 |
|---|---|---|
| WAPER's clustering, 0.030 | 18 | 4 |
| no clustering, 0.020 | 23 | 12 |

## Decisions

None by Joy yet. No default changed, no bar moved. September has now been used.

## Next

Proposed: stop adding variants. Use WAPER's existing graph with a gradient threshold of 0.030 at the hour, as a descriptive label, and state its record with it: in these two weeks it finds
18 of 29 of Joy's pairs and wrongly joins 4 of 93. Known misses: long meridional ridges, winds under 20 m/s, trains whose packets are far apart (7-11-12 on 15 September).
