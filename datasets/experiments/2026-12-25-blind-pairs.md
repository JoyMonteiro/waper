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

The 16 maps hold 451 pairs: 274 agreed (61%) and 177 disputed, so mark 3 is met. The rest waits for Joy's judgements.
