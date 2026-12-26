# Wavetrains from a graph of ridge and trough tracks

**Status:** approved by Joy on 2026-12-26 with the marks below, as a trial in `scripts/`. The rule against building Design B's
union graph is lifted for this trial only. The package, its defaults and Gate G2 (failed) stay as they are.
Results: `datasets/experiments/2026-12-26-follow-regions.md` (test 1: passed without vectors; gaps then cut to one missing hour, agreed by Joy) and
`2026-12-26-region-wavetrains.md` (test 2: **missed**, so the design stops here).

**Idea.** Follow every ridge and trough, however weak. Link neighbouring tracks, and let each link add up over two days.
Only then decide, with one threshold, which tracks form a wavetrain. Noise is short-lived, so its links stay weak without
being filtered first.

**Why it could follow the energy (conjecture).** In April–November 2024 ridges and troughs moved at about 7 m/s and the
energy at about 12. If the energy gets ahead because old ridges fade while new ones grow downstream, a group that holds
both should move with the energy. Tests 2 and 5 can refute this.

## Steps

1. **Regions.** Each maximum of v (ridge) or −v (trough) in the raw hourly 1° wind owns the area that slopes up to it. No
   smoothing, no minimum strength. Two maxima in one long ridge stay separate.
2. **Tracks.** Move each region one hour ahead with motion vectors. It continues as the region it overlaps most, if each is
   the other's best match. If a track ends, the vectors carry it for up to 12 h, and it resumes if a new region appears there.
3. **Links.** A ridge track and a trough track are linked by the wind change per km between them (today's gradient), summed
   over the hours within ±24 h and divided by all 49. Hours when one is missing, or they do not touch, count as 0. So a
   3-hour track gets at most 3/49 of its hourly strength.
4. **Wavetrains.** At each hour, a chain of links above **one threshold** forms a wavetrain. It is the same wavetrain in the
   next hour if most of its energy (v² over its regions) stays together. Merges and splits are recorded as events. Its
   position is the energy-weighted centre of its regions.

**Settings:** only the link threshold is tuned. Fixed now: ±24 h, 12 h, and 300 km for the vectors (600 km matched nearly
the same).

## Against Valsangkar et al. (2019, sections 2.3–2.4)

- **Same:** regions, not centres, are linked by optical flow; tracks are grouped in a moving window by single linkage.
- **They filter more:** a threshold on the field first, and tracks shorter than the window (54 h) are dropped. Here both
  stay and count for little.
- **They group tracks that lie close together.** Here it is the ridge–trough gradient, because members of a wavetrain are
  thousands of km apart.
- **They connect two windows if any track runs through both.** Here most of the energy must, or wavetrains could chain
  around the hemisphere.

## Tests, in order; stop at the first failure

| Test | Now | Mark |
|---|---|---|
| **1a.** Following, synthetic (S01, S07 with ERA5-like noise) | not measured | 90% of hourly joins stay on the same true ridge or trough |
| **1b.** Following, ERA5, 12–18 Oct 2024: hours of ridges and troughs reaching 20 m/s that lie in tracks of 24 h or more | 29%, following points | 60%, and better than with vectors from another day |
| **2.** Handover, flicker, two packets (S01–S07, S13) | envelope tracker misses S04 and 7 of 10 S07 | reset plan §6: one wavetrain per packet, energy speed within 10%, no welding |
| **3.** Joy's 182 pairs (sets the threshold) | 22 of 42 right, 8 of 140 wrong | more than 22 right, at most 8 wrong, and better than distance alone |
| **4.** New blind maps, threshold frozen | – | set before tracking |
| **5.** Speed in ERA5 (0 = ridges and troughs, 1 = energy) | 0.17 to 0.77, by field | at least 0.75 |

The 90% and 60% are my judgement, not derived. If other days' vectors do as well in 1b, the vectors are dropped.

## What could go wrong

- **Following fails.** Single maxima were followed for a median of 3 h, because they flicker inside a ridge. Regions should
  be steadier, since a lost maximum's area passes to its neighbour. That is untested, so it comes first.
- **One giant group,** as feared for Design B. Every test reports how often one wavetrain spans more than 180° of longitude.
- **Slow planetary waves** are in the raw wind and could bridge two wavetrains.
- **Late joining.** A new ridge has only about half its link strength in its first hour.
- **What to join may stay hard.** On the blind pairs, distance alone ranked as well as the gradient.

## Decisions for Joy (both agreed, 2026-12-26)

1. Lift the rule "do not build Design B's union graph" for this trial. Here whole tracks are the nodes, and a wavetrain is
   never everything connected over the whole run.
2. Accept or change the marks before anything runs.
