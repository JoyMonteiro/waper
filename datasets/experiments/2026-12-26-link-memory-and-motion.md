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

## Addendum: two levels for ridges and troughs (`scripts/node_memory.py`, rule committed in the script before the run)

A ridge or trough starts at 20 m/s and is kept while it stays above a weaker level (15 main setting; also 12 and 10) for up to 2, 6 or 12 h.

- **No judged pair changes at a link threshold of 0.030**: 22 of 42 right and 8 of 140 wrong at every level, reach and direction, the same as one threshold of 20 m/s. Simply lowering the
  level to 10 m/s changes nothing either.
- Checked that this is not a bug: 6579 of the 16238 stored points are weaker than 20 m/s, but only 522 of those lie in a judged packet. At the map hour they add 2 links of 0.030 to the 43 there.
- **None of the 13 short breaks with no link is bridged.** The points are not weak there.
- Correction to `2026-12-25-blind-pairs.md`: packet 3 on 25 August is said to have no ridge or trough of 20 m/s. A ridge of 28 m/s is given to it 3 h before and 2 h after the map, and in between
  the grouped point lies elsewhere. So this is a matter of how extrema are grouped and assigned to packets, not of a weak ridge.

## Next

Parked on 26 December 2026: Joy asked whether tracking wave energy is the real aim. See `2026-12-26-energy-speed.md`.
