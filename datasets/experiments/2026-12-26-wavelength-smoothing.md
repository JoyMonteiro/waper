# 2026-12-26: does energy smoothed over one wavelength give one patch per wavetrain?

## Question

A tracked energy peak falls to a fifth within 1000 km on either side, so it may be a single ridge or trough and not a packet (conjecture, `2026-12-26-energy-handover.md`). If so, energy smoothed over about one
wavelength should put the packets Joy joins into one patch, and those kept apart into different ones.

## Setup (written and committed before the first run)

- **Rule:** *smooth the wave energy over one wavelength; two packets are in the same wavetrain if going uphill from each leads to the same maximum.* No energy threshold, no link, no distance limit.
- **Energy:** amplitude² of the `total` trial field (saved 6-hourly on 2.5°, 20-75°N). Smoothing: area-weighted Gaussian of great-circle distance, full width at half maximum 4200 km (one wavelength at zonal
  wavenumber 6-7, 45-50°N). That width is the only setting and 4200 km is the main one. Widths 1500-8000 km are shown as exploration.
- **Pairs:** the 182 judged by Joy (42 joined, 140 kept apart), on 22 maps. All were seen before, so a pass still needs new maps.
- **Marks, all at 4200 km:**
  - **M1:** no worse than the link rule on both counts (22 right, 8 wrong) and better on one.
  - **M2:** more right joins than chaining packets nearer than a fixed distance, at the largest distance that gives no more wrong joins. Otherwise distance alone does the work.
  - **M3:** share of right joins minus share of wrong joins above the 97.5th percentile of the same packets placed on the energy of other days of that month (5 to 25 days away, same hour). Otherwise patch size alone does the work.
- The rule is used further only if all three hold.
- **Exploration, no mark:** also join two maxima when the pass between them is at least a fraction of the lower one.

This is not the rejected "threshold the Zimin envelope to define extent": the patch only labels packets, no extent is taken from it and nothing is thresholded.

## Artifacts

`scripts/smoothed_energy_patches.py`; output in `datasets/figures/2026-12-26-wavelength-smoothing/` (git-ignored).

`scripts/smoothed_energy_why.py` was written after the first results (post hoc). `marks.txt`, `passes.txt`, `why.txt` hold the full tables.

## Findings

**The rule fails and is not used: at 4200 km it finds 38 of the 42 joins but also joins 74 of the 140 pairs Joy keeps apart.**

| Mark (4200 km) | Result | |
|---|---|---|
| M1: no worse than the link rule (22 right, 8 wrong) | 38 right, 74 wrong | fails |
| M2: better than distance alone | 38 right against 29 | passes |
| M3: right share minus wrong share above other days | 0.38 against 0.10 (97.5th percentile 0.30) | passes |

- **Why:** a 4200 km smoothing leaves about two patches around 47.5°N (13,000 km each), so separate wavetrains share one. The median wrong join is 19° apart in latitude, the median right one 10°.
- **No width rescues it (exploration):** 2000 km gives 15/11, 2500 km 21/21, 3000 km 22/41. Joining patches across high passes gives 32/38 at best (2000 km, pass 95%).
- **The patches do carry information** (M2, M3): they are better than distance and than the energy of other days, but too coarse to name a wavetrain alone.

**Post hoc, on the same pairs: the patch works as a filter on the links.** *Two packets are linked if the ridge–trough gradient reaches the threshold and both lie in one 4200 km patch.* Right/wrong:

| Gradient (m/s per km) | Link alone | Link inside one patch |
|---|---|---|
| 0.030 | 22/8 | 22/7 |
| 0.026 | 26/34 | 25/13 |
| 0.020 | 30/43 | 27/18 |
| 0.015 | 31/51 | 27/19 |

- Wrong joins grow from 7 to 19 over this range instead of 8 to 51, so the threshold matters less.
- Patches of other days, same size, do not do this (0.026: 16/17 on average; none of 1000 draws as good on both counts). Neither does a limit on the length of a link (0.026: 25/28 at 6000 km).
- On the 60 blind pairs alone the gain is small (0.026: 7/4 against 7/6; 0.020: 9/9 against 10/14). Most of it comes from the October and September maps.
- Not a tested result: many combinations were tried on pairs already seen, and 0.026 with a 4200 km patch was picked from the table.

## Decisions

None by Joy yet. The patch rule stops here.

## Next

Freeze "link of at least 0.026 inside one 4200 km patch" and test it on new maps that Joy reads first, against the 0.030 link alone.
