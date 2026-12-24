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

18 peaks of 24 h or more, of 24 tracks; 7, 7 and 10 of them at the three times. Joy's reading is awaited.
