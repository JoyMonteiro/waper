# 2026-12-26: do links between ridge and trough tracks give one wavetrain per packet? (test 2, synthetic)

**Written and committed before the first run on any of these scenes.** Design: `superpowers/plans/design/2026-12-26-ridge-trough-track-graph-design.md`.
Joy's go-ahead: 2026-12-26, with gaps cut from 12 h to **one missing hour** (chosen after seeing test 1).

## Question

With ridges and troughs followed as whole regions, is there one link threshold at which each synthetic packet is one wavetrain that moves with its energy, and two packets stay two?

## Setup

- **Tracks:** `follow_regions.follow`, no vectors, at most one missing hour.
- **Links:** a ridge and a trough region that touch are linked by WAPER's own gradient, (ridge top − trough top) ÷ distance × east–west share of the direction, summed over the 49 hours within 24 h and divided by 49.
  WAPER's separate cuts on longitude separation and steepness are not used.
- **Wavetrain:** two or more tracks alive at that hour and joined by a chain of links at or above the threshold. A track in its one missing hour counts as alive.
- **Identity:** the same wavetrain an hour later if each of the two holds more than half of the other's energy (v² × area). Merges and splits are not recorded yet; no bar here uses them.
- **Scenes:** the benchmark's own S01–S06, all ten S07, and the nine S13 with a bar (separation 1.5 packet widths or more, valley 50% or more), built hourly at 1° because the design needs hourly 1° wind
  (the benchmark's scorecards use 2.5° and 6 h). Wavetrains are formed, and scored, only where the 49 hours lie inside the scene, so the first and last day are left out.

## Mark

The bars of the reset plan §6, as coded in `benchmarks/bars.py`, on the 25 scenes without added noise. The threshold is not known before test 3, so:
**there must be one threshold, the same for all, at which all 25 scenes pass.** Tried: 0.004 to 0.040 m/s per km in steps of 0.002. If there is none, test 2 is missed and the design stops here.

**Expected: a miss.** A gradient depends on wavelength as well as strength. The 35 m/s packet of S04 (wavenumber 4) has at most 70 m/s over about 3200 km, 0.022 m/s per km. In S13 (wavenumber 7, separation 1.5, valley 50%)
the link across the valley is about 0.029, by the same arithmetic. A threshold low enough to keep S04 whole should weld S13.

**Reported, no mark:**
- the same with ERA5-like noise of 6 m/s (one seed);
- links at the hour itself, without the 49-hour sum, to see whether the sum blurs the valley;
- the wind change in m/s, not divided by distance (8 to 80 m/s in steps of 4), to see whether the wavelength is what fails;
- how often one wavetrain spans more than 180° of longitude.

**Checked before the run,** on a made-up standing wave that is not one of the scenes: the links equal the gradients worked out by hand, and the wave is one wavetrain, centred where it should be.

## Artifacts

`scripts/region_wavetrains.py`; output in `datasets/figures/2026-12-26-region-wavetrains/` (git-ignored).

## Findings

**A first run is void for S01–S06** because of a bug in `follow_regions.regions`, found because all six failed at every threshold with exactly one wavetrain too many. The packets' axis (50°N) lies halfway between two
grid rows, so every ridge had two exactly equal maxima and became two regions, a northern and a southern half. Equal neighbours now count as one maximum. No rule or mark changed. The whole test is run again.
