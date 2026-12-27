# 2026-12-26: does overlap linking make the monogenic envelope usable, and can a higher level mend what still breaks?

**Written and committed before the first score.**

## Question

One-to-one overlap was the best linker on the zonal (Zimin) envelope (`2026-12-26-candidate-tracks.md`). That envelope weakens tilted packets. The monogenic one keeps them, but dips between ridges and troughs and so breaks packets. Joy: *"Go ahead, run
overlap on the monogenic envelope. Handling breaks and merges at a higher level is exactly how Vijay would do it"*.

## Setup

- The linkers of `candidate_tracks.py`, unchanged: `position`, `single`, and `many` (the case it is meant for: two lasting peaks in one envelope). T21, 24 h mean, 14 m/s floor, 5 m/s persistence as in the package.
- D of `many` from the ERA5 curve of this envelope by the same rule: the knee, or 1000 km if the curve is flat. Fixed before any score.
- Same zoo (seeds 0-99), judged 6-hourly scenes, 13 metamorphic scenes and ERA5 April-November 2024. The sealed zoo is not run.

## Marks

The monogenic envelope replaces the zonal one in the trial only if, with `single` or `many`:

1. it meets the three zoo bars of the reset plan: IDF1 at least 0.85, POD at least 0.90, FAR at most 0.20;
2. it finds more of the packets tilted by 20 degrees or more than the zonal envelope with `single` (95% interval of the difference above zero, seeds resampled; found = one track covers at least half of the scored steps);
3. on ERA5 its tracks move with the energy, place at least 0.75.

Otherwise the zonal envelope stays. Reported without a mark: scenes, robustness, the ERA5 statistics.

**Can a higher level mend it?** (reported, no mark) A higher level can join pieces only if the lower level recorded that they are connected. For the zoo:
- of the packets followed by two or more tracks, the share whose tracks are all connected by recorded splits and mergers;
- of the recorded splits and mergers between tracks that follow a packet, the share between two different packets. These are links a user or a rule would have to refuse. A few are true mergers in the zoo.

**Expected.** Overlap removes breaks where the peak jumps inside one envelope, not where the dip makes two lasting peaks. IDF1 should rise from 0.61 but stay below 0.85.

**D, before any score:** the curve is flat again (620 tracks from 0 to 750 km, 601 at 1000, 500 at 2000, 268 at 4000 km), so `many` uses 1000 km.

## Artifacts

`datasets/figures/2026-12-26-overlap-monogenic/` (git-ignored): `knee.txt`, `zoo.txt`, `scenes.txt`, `robust.txt`, `real.txt`, `why.txt`, `zoo.pkl`, `real.pkl`. `why` (scripts/overlap_fields.py) is post hoc.

## Findings

**Overlap improves the monogenic envelope a lot, but it misses marks 1 and 3. The zonal envelope stays.**

| Zoo, seeds 0-99 | IDF1 | POD | FAR | surplus | found, tilt below 20 (223) | found, tilt 20 or more (91) |
|---|---|---|---|---|---|---|
| zonal, position | 0.806 | 0.898 | 0.138 | 95 | 0.92 | 0.84 |
| **zonal, single** | **0.864** | 0.914 | 0.153 | 40 | 0.93 | 0.87 |
| monogenic, position | 0.614 | 0.780 | 0.142 | 316 | 0.76 | 0.84 |
| monogenic, single | 0.732 | 0.904 | 0.169 | 181 | 0.89 | 0.93 |
| monogenic, many (1000 km) | 0.767 | 0.936 | 0.209 | 151 | 0.93 | 0.96 |

- **Mark 1, missed:** IDF1 0.73 and 0.77 against 0.85; `many` also misses FAR. `single` minus `position` on this envelope: 0.093 to 0.146.
- **Mark 2, passed by `many` only:** tilted packets found, minus zonal `single`: `single` -0.013 to 0.152, `many` 0.011 to 0.176.
- **Mark 3, missed:** place 0.22 (`single`) and 0.44 (`many`) against 0.75: 8.2 and 9.2 m/s where the energy moves at 12.0 and ridges and troughs at 7.1. Linking does not change that the peak of this envelope stays with a ridge or trough.
- **Here `many` beats `single`** (IDF1 difference 0.012 to 0.057), as it should where one envelope has two lasting peaks. On the zonal envelope it did not.
- Scenes: `position` 36, `single` 39, `many` 40 of 52 (zonal: 44, 43, 43). S04 still breaks. On the closest pairs of S13 this envelope does better than the zonal one: it misses 1 variant where that misses 5 or 6.

| Agreement | M1 | M5 | M6 | | ERA5: tracks a month | kept by Souders' filters | breaks per 100 days | same reversed |
|---|---|---|---|---|---|---|---|---|
| position | 0.970 | 0.824 | 0.971 | | 46 | 16.6 | 1.72 | 0.73 |
| single | 0.986 | 0.904 | 0.976 | | 53 | 14.3 | 0.19 | 0.86 |
| many | 0.993 | 0.940 | 0.952 | | 75 | 15.1 | 0.33 | 0.59 |

**Can a higher level mend the breaks? Overlap leaves fewer of them, but records the connection for too few.**

| Packets followed by several tracks | broken | pieces connected | **no connection recorded** | wrong links |
|---|---|---|---|---|
| zonal, position | 71 | 60 | **11** | 25 of 116 |
| zonal, single | 37 | 11 | **26** | 12 of 27 |
| monogenic, single | 108 | 56 | 52 | 18 of 167 |
| monogenic, many | 102 | 64 | 38 | 33 of 165 |

- The connected counts hold when only links between a packet's own tracks are used (60, 11 and 55; post hoc), so they do not come from chains through other packets. "Wrong" includes the few true mergers in the zoo.
- **What separates the 26 pieces (post hoc):** 16 follow one another, a median of 18 h and 3900 km apart; 10 exist side by side, 3200 km apart.
- **Likely reason (not tested):** `single` records a split or merger only where two envelopes share half of the smaller one's area. `position` asks only whether the peak lies in the other's basin. The strict rule is right for continuing a track and too
  strict for remembering that two tracks touched.

**Limits.** Development seeds only. The zoo's packets move at 15-35 m/s, faster than the 12 m/s of ERA5's energy, so mark 3 rests on ERA5 alone.

## Decisions

None by Joy yet. By the marks the zonal envelope stays in the trial. No default has changed.

## Next

Keep one-to-one overlap for continuing a track, and beside it record every overlap between two tracks with its strength: the motion graph of Valsangkar et al. Count again how many broken packets are then connected, and how many links are wrong. That graph and the
table of tracks are what a higher level or a GUI would work on.
