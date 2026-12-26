# 2026-12-26: is linking envelopes by overlap, with many candidate tracks, more reliable than linking peaks by position?

**Written and committed before the first run on any benchmark scene or on ERA5.** Only made-up blobs were run before (`check`).

## Question

Joy (2026-12-26): all we care about for now is tracking envelopes, as in Souders et al. (2014) or Ghinassi et al. (2018). Which packets belong together is decided later, by a user who filters tracks in a GUI;
thresholds only make sense for statistics (Pandey et al. 2020). On overlap linking: *"But draw multiple tracks from each envelope to another like vasangkar -- that is what makes the tracking robust there"*.

## Setup

Field, smoothing, floor (14 m/s) and maxima are those of `Waper.track_packets` with the zonal envelope (wavenumbers 3-11), the field nearest to Souders' and the one that moved with the energy in
`2026-12-26-energy-speed.md`. An envelope is a maximum and the pixels of at least 14 m/s that climb to it. Only the linking differs (`scripts/candidate_tracks.py`):

- **position** (now): each peak goes to the track whose expected position is nearest.
- **single**: each envelope continues the track with which it shares most area, if that is at least half of the smaller of the two (the 50% of Souders et al., who do not say of which). One to one.
- **many** (after Valsangkar et al. 2019, sections 2.3 and 2.4):
  1. Two envelopes 6 h apart are linked if they share at least half of the smaller one's area. Any number of links per envelope.
  2. Every route along the links that lasts 24 h is a candidate track.
  3. Candidates whose root-mean-square distance over those 24 h is at most D are one group (single linkage). The strongest envelope of the group gives its position.
  4. A group continues as the group 6 h later with which it shares most candidates. What is left over starts or ends a track.

  At the end, a track must once have reached the persistence that `position` needs to start one (5 m/s), and an envelope claimed twice goes to the older track.

**Differences from the paper.** Overlap replaces optical flow, because vectors did not help from step to step (`2026-12-26-follow-regions.md`). The window is 24 h, not 54 h: it is our smoothing length, and half of the zoo's packets
are scored for less than 36 h. A continuation is one to one, because the scores need one track per packet; the paper keeps every path through the graph of groups. **A track shorter than 24 h cannot exist in `many`**, which costs it short packets.

**D is taken from a curve, as in the paper, before any score is seen:** number of ERA5 tracks (NH, April-November 2024, 6-hourly) for D = 0 to 4000 km in steps of 250; the knee is the point farthest below the straight line from the first
to the last point. The paper finds a flat part beyond the knee. If there is none here, that is reported.

## Marks

`many` is worth using only if all four hold against `position`, and if it also beats `single` in mark 1 (otherwise the simpler one is used, if it passes):

1. **Zoo** (development seeds 0-99): IDF1 higher, 95% interval of the difference (seeds resampled) above zero; POD not lower and FAR not higher by more than 0.01.
2. **Judged scenes** with a 6 h step: at least as many meet their bars.
3. **Robustness** on the 13 metamorphic scenes: mean agreement not lower for 1 m/s noise (M1), time reversed (M5) and the middle half alone (M6).
4. **ERA5**: fewer breaks per 100 tracked days, a break being an end at 20 m/s or more that is not a merger; and the tracks still move with the energy, place at least 0.75 on the scale of `2026-12-26-energy-speed.md`.

The bars of the reset plan are not changed. Reported without a mark: D 500 km lower and higher, a 48 h window, Souders' filters (2 days, 40 degrees east) on ERA5, and ERA5 with time reversed and with noise.

**Expected.** Between 6 h steps an envelope moves a few hundred km and is a few thousand km wide, so all three should make mostly the same links. They should differ where a peak jumps inside its envelope or two peaks flicker.
A gain should show as fewer surplus tracks. The risk is that `many` groups two packets close together (S13).

**Limits known now.** Mark 4 is partly built in: overlap can hardly end a strong envelope without calling it a merger. Marks 1-3 do not have this problem.

## Amendment, before any score was seen

- **There is no knee.** The number of ERA5 tracks is flat from D = 0 (470) to 1250 km (470) and then falls slowly (426 at 2000 km, 264 at 4000 km). By its letter the rule gives D = 0. On the flat part D makes no difference, so
  **D = 1000 km** is used for `many`; 500 and 1500 km are reported. `position` gives 289 tracks and `single` 337.
- **Why (counted in October 2024):** 90% of the smoothed envelopes have exactly one link to the next step. The median window has 8 candidates for about 6 envelopes. The paper's curve starts with a steep fall because each cyclone
  has many near-identical candidates. T21 and the 24 h mean leave one maximum per envelope, so there is hardly anything to group.
- **A fourth way of linking, `many, raw`:** the same rule on the zonal envelope without T21 and the 24 h mean, keeping every maximum with a persistence of 0.5 m/s or more. This is where many candidates per envelope exist, and it filters
  last instead of first. Its D comes from its own curve by the same rule (on a flat part, 1000 km). It is held to the same four marks against `position`. `position` and `single` on the raw envelope are reported without a mark, to
  separate the effect of the field from that of the candidates.
- **The raw envelope does have a knee, at 1500 km** (1851 tracks at 0, 897 at 1500, 619 at 2500 km; `position` 410 and `single` 775 on the same field). `many, raw` uses **D = 1500 km**; 1000 and 2000 km are reported.
  Written before any score.

## Artifacts

`datasets/figures/2026-12-26-candidate-tracks/` (git-ignored): `knee.txt`, `knee_raw.txt`, `zoo.txt`, `scenes.txt`, `robust.txt`, `real.txt`, `why.txt`, `zoo.pkl`, `real.pkl`. A first scoring run was stopped before it printed
any score (its lookup of results failed) and was repeated in full.

## Findings

**Both ways with many candidates miss the marks and do not beat one link per envelope. One-to-one overlap is the best linker on the zoo, but it misses three of the four marks too, each narrowly.**

| Mark (against `position`) | position | single | many | many, raw |
|---|---|---|---|---|
| 1. Zoo IDF1 | 0.806 | **0.864** | 0.852 | 0.822 |
| ... 95% interval of the difference | | 0.042 to 0.075 | 0.028 to 0.064 | -0.006 to 0.038, misses |
| ... POD | 0.898 | 0.914 | 0.898 | 0.911 |
| ... FAR, at most 0.01 higher | 0.138 | 0.153, misses | 0.173, misses | 0.206, misses |
| 2. Judged scenes, of 52 | 44 | 43, misses | 43, misses | 42, misses |
| 3. Agreement: M1 noise | 0.973 | 0.993 | 0.989 | 0.948, misses |
| ... M5 time reversed | 0.902 | 0.934 | 0.985 | 0.973 |
| ... M6 middle half | 0.994 | 0.992, misses | 0.969, misses | 0.985, misses |
| 4. ERA5: breaks per 100 tracked days | 1.48 | 0.37 | 0.39 | 2.33, misses |
| ... place, 1 = moves with the energy | 0.80 | 0.77 | 0.96 | 1.16 |

`many` against `single` on the zoo: IDF1 -0.024 to -0.002. `many, raw` against `single`: -0.061 to -0.024.

- **`single` meets all three zoo bars of the reset plan (IDF1 0.85, POD 0.90, FAR 0.20) on the development seeds.** No earlier combination on the present zoo did. The sealed seeds were not run. Surplus tracks fall from 95 to 40.
- **Where the scenes are lost:** S13 with a separation of 1.5 or 2 packet widths, S14, S15 and S29 fail in every version. `single` and `many` also join the two packets of S13 at separation 2 and a 90% valley. `many, raw` passes that one but breaks two
  of the flicker scenes (S07).
- **Candidates do help where there is no smoothing (reported, no mark).** On the raw envelope IDF1 is 0.751 with `position`, 0.816 with `single` and 0.822 with `many`. Smoothing does more: `single` rises from 0.816 to 0.864.
- **D hardly matters:** 0.852 to 0.856 for 500 to 1500 km smoothed; 0.815 to 0.832 for 1000 to 2000 km raw. A 48 h window costs detection (POD 0.70).
- **My cut leaves stubs (post hoc).** Where two groups claim one envelope the older keeps it, and 36% of the ERA5 tracks of `many` are then shorter than 24 h (`single` 20%, `position` 12%). Without tracks shorter than 24 h, in every version,
  the order stays:

| Zoo without tracks shorter than 24 h | IDF1 | POD | FAR | surplus |
|---|---|---|---|---|
| position | 0.815 | 0.866 | 0.109 | 57 |
| single | 0.871 | 0.882 | 0.106 | 28 |
| many | 0.860 | 0.898 | 0.128 | 31 |
| many, raw | 0.839 | 0.914 | 0.124 | 70 |

- **ERA5, April-November 2024, 6-hourly, after Souders' filters (2 days, 40 degrees east):**

| | tracks a month | kept a month | mean days | mean degrees east | same when time is reversed | same with 1 m/s noise |
|---|---|---|---|---|---|---|
| position | 36 | 16.5 | 8.5 | 123 | 0.75 | 0.97 |
| single | 42 | 15.3 | 7.7 | 116 | 0.89 | 0.99 |
| many | 58 | 14.5 | 8.8 | 139 | 0.61 | 0.96 |
| many, raw | 112 | 27.4 | 7.0 | 116 | 0.69 | 0.73 |

**Reading (conjecture).** In Valsangkar et al. grouping candidates replaces smoothing: noise makes many near-identical tracks, and the group averages over them. Here T21 and the 24 h mean do that job first and, on the zoo, do it better. The zoo was
built with smooth packets, which may favour smoothing.

**Limits.** This tests one version of the paper's idea: overlap instead of optical flow, 24 h instead of 54 h, one continuation per group. Fewer breaks in mark 4 are partly built in. Tracks are cut at month ends.

## Decisions

None by Joy yet. No default has changed.

## Next

Joy: whether `single` becomes the trial linker although it misses three marks narrowly (FAR 0.015 higher where 0.01 was allowed, one scene of 52, M6 lower by 0.002). Then a table of all tracks with their properties, for the GUI.
