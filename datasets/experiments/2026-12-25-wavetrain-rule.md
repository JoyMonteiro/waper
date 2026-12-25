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

Joy's reading is awaited.
