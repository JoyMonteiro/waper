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
