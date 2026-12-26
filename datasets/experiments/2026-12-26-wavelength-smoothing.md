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
