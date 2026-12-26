# 2026-12-26 — do motion, or a second weaker threshold with memory, improve the wavetrain links?

## Question

Two ideas of Joy's, after the label missed 9 of 13 joins on new days (`2026-12-25-blind-pairs.md`):
- *Motion:* "We would expect envelopes that belong to different RWPs to move in different directions."
- *Memory:* identify on several thresholds, "and for links that disappear for a step or two, see if they re-appear based on whether the link existed in a sub-threshold RWP".

Exploration on the 182 pairs Joy has judged (42 in one wavetrain, 140 not, 22 maps). No pass mark was set.

## Setup

- **Motion** (`scripts/pair_motion.py`): straight-line fit to each packet's marker within 12 or 24 h of the map. Compared: length of the difference of two velocities, and the angle
  between them. Null: velocities shuffled among the packets of each map.
- **Memory** (`scripts/link_memory.py`): a direct link is on if its gradient is at least 0.030 m/s per km, or if it is above a weaker threshold now and at every hour to an hour at
  most REACH hours away at which it reached 0.030. Main setting, chosen first: 0.020, 12 h, looking both ways. To help, it must give more right joins than one lower threshold with as many wrong ones.

## Artifacts

`motion.txt`, `motion_pairs.csv`, `links.txt`, `links/` (hourly links within 12 h of each map) in `datasets/figures/2026-12-25-blind-pairs/` (git-ignored).

## Findings

### Motion does not separate wavetrains

Median velocity difference 10.7 m/s within a wavetrain and 10.0 m/s otherwise; median angle 41° and 33°. A pair of one wavetrain is the more alike 45% of the time (shuffled: 48%; p = 0.75; the 12 h
fit gives 49%). Vetoing links between packets that move more than 90° apart removes 8 of 43 wrong joins at 0.020, and 3 of 30 right ones. Conjecture: 92% of the packets move east (median 8 m/s), so separate
ones look alike, while markers of one wavetrain still jump between crests. Only the mean motion over one or two days was tested, not motion as an aid to follow one packet across a gap.

### Memory makes the links steadier but does not choose better ones

| Rule | Right (of 42) | Wrong (of 140) |
|---|---|---|
| 0.030 alone | 22 | 8 |
| 0.028 alone | 23 | 11 |
| 0.026 alone | 26 | 34 |
| 0.030, held at 0.020 for 2 h, both ways | 23 | 10 |
| 0.030, held at 0.020 for 6 h, both ways | 23 | 15 |
| 0.030, held at 0.020 for 12 h, both ways (main setting) | 25 | 27 |
| 0.030, held at 0.020 for 2 h, looking back only | 22 | 8 |

It moves along the same trade-off as a lower threshold. The weak threshold hardly matters (0.010 to 0.025); the reach does.

**The blinking is real.** Links that reach 0.030 go off and come back 67 times within the windows, 37 of them for 1–2 h. In 21 of those 37 the link stays above 0.020 throughout; in 13 there is at some hour no
link at all between the two packets, which no threshold on links can bridge.

| Rule (looking back) | Still on 1 h later | 3 h later |
|---|---|---|
| 0.030 | 82% | 66% |
| 0.030, held at 0.020 for 2 h | 87% | 69% |
| 0.030, held at 0.020, no limit | 90% | 76% |

Part of this gain is by construction: holding a link makes it last.

### Limits

- Memory was applied to links between packets, with the ridges and troughs always identified at 20 m/s. Identifying whole RWPs at several thresholds, ridges and troughs included, was not tested.
- Joy judged one hour per map, so these pairs cannot say whether a held link is right at the hours in between.
- October chose the 0.030, and several settings were compared on the same pairs.

## Decisions

None by Joy yet. No default, bar or rule changed.

## Next

Proposed: repeat the memory test with ridges and troughs also identified on two levels (start at 20 m/s, keep down to a weaker level), since 13 of the 37 short breaks and 2 of the 9 missed joins have no link to lower a threshold on.
