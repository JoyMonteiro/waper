# 2026-12-25 — does the three-vote triage hold on months it has not seen? 60 pairs, judged blind

## Question

On Joy's 122 pairs the wavetrain label was wrong in 3% of the pairs where graph, envelope and contours agree and in 27% of the others (`2026-12-25-vote-triage.md`). One of the two
months also chose the label's threshold. Does the difference survive on new days, and what is the label's error rate over April–November 2024?

## Setup, written before any of these days was tracked (`scripts/blind_pairs.py`)

- **Maps:** 12Z on the 5th and the 25th of each month, April–November 2024: 16 maps. None lies in a week Joy has judged (12–18 September, October, November).
- **Packets:** tracks of the total-band field (n 4–24) over the five days centred on the map, with markers over at least 24 h and one at the map hour. Numbered eastward from 0°E on each map.
  The earlier maps used a seven-day window, so a packet near its start or end can differ.
- **Label and votes:** exactly as in `2026-12-25-vote-triage.md` (gradient 0.030 m/s per km; valley 70%; 15° of latitude). Nothing retuned.
- **Sample:** all pairs on the 16 maps are split into agreed and disputed. 30 are drawn at random from each pile, without replacement, seed 20261225, with no limit per map.
- **Joy sees** v and the numbered packets, and the pairs to judge in random order: same wavetrain, not, or unsure. Not the pile, the votes or the label. "Same wavetrain" includes
  packets joined through others in between. Unsure pairs are left out of the score.
- **Display:** one north-polar stereographic map per day (Joy asked for a single map). The 122 earlier pairs were judged on two longitude–latitude panels, so the reading conditions differ.

**The triage holds if all three do:**
1. the label is wrong more often in the disputed sample than in the agreed one (Fisher's exact test, one-sided, p < 0.05);
2. at most 2 of the 30 agreed pairs are wrong (if some are unsure, at most 7% of those judged);
3. at least half of all pairs on the 16 maps are agreed.

If the earlier rates hold, about 1 against 8 wrong pairs are expected. Thirty pairs cannot show that the agreed pile is below 5% wrong: even 0 of 30 is compatible with about 10%.

**Also reported:** the label's error rate over all pairs, each pile's rate weighted by the pile's size, with an interval from resampling whole maps; and separately, wrong joins and missed joins.

## Artifacts

`packets.csv`, `pairs.csv`, `picks.csv` (the 60 pairs with their votes; SHA-256 starts `ea4c1ad7d450519d`) and `pairs_MMDD.png` in
`datasets/figures/2026-12-25-blind-pairs/` (git-ignored). Rules committed in `db4e1b9`, before the days were tracked; afterwards only the margins of the maps changed in the script.

## Joy's answers (26 December 2026), recorded before scoring

- Yes (13): 3, 6, 8, 17, 28, 31, 32, 33, 36, 38, 39, 40, 57.
- "No-ish" (3): 2, 12, 34. Counted as no, because that is the side Joy leans to; the score with them left out and with them as yes is reported beside it.
- No: the other 44. No "unsure".

## Findings

The 16 maps hold 451 pairs: 274 agreed (61%) and 177 disputed, so mark 3 is met. 

### The triage fails: agreement of the votes says nothing about whether the label is right

| Mark | Result | |
|---|---|---|
| 1. wrong more often where disputed | 6 of 30 disputed, 7 of 30 agreed (Fisher p = 0.73) | fails |
| 2. at most 2 of 30 agreed pairs wrong | 7 of 30 (95%: 10–42%) | fails |
| 3. at least half agreed | 61% | met |

With the three "no-ish" pairs left out or counted as yes, marks 1 and 2 fail in the same way. In 6 of the 9 missed joins all three votes say "not the same", so the misses sit in the agreed pile.

### The label misses most of Joy's joins here

- It finds 4 of 13 yes pairs and joins 4 of 47 no pairs (18 of 29 and 4 of 93 on the earlier maps). Weighted by pile size it is wrong on 22% of all pairs (8–36%, whole maps resampled):
  16% missed, 6% wrongly joined.
- Joy joins about 21% of pairs here and joined 24% before, so the new polar map did not visibly change how readily Joy joins.
- **Why (post hoc, `gaps.txt`):** for 7 of the 9 missed pairs a chain exists at 0.018–0.029 m/s per km, below the 0.030 threshold. The other two both involve packet 3 on 25 August, which has no
  ridge or trough of 20 m/s or more assigned to it (a grouping effect, not a weak ridge: see the addendum of `2026-12-26-link-memory-and-motion.md`). Lowering the threshold to 0.020 finds 10 of 13 and wrongly joins 14 of 47.
- Distance alone ranks these pairs as well as the gradient does (a yes pair ranks above a no pair 77% and 78% of the time).
- Letting the chain pass through peaks that live less than 24 h changes one pair; dropping the clustering of extrema does not help (5 of 13, 4 of 47).

## Decisions

None by Joy yet. The three votes should not be used to decide which labels need no check.

## Next

See `2026-12-26-link-memory-and-motion.md`.
