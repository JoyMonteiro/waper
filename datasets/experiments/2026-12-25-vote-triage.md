# 2026-12-25 — can graph, envelope and contours sort out which wavetrain labels need a human?

## Question

Joy: *"we'll eventually want to evaluate this on a few years worth of RWP data. clearly looking at individual images is not scalable -- how do you propose a verification
could be done more automatically (at least at a higher level, with some edge cases requiring human verification) using contours, graphs and envelopes?"*

Proposal under test: let the three representations vote on each pair of packets, accept the pairs on which they agree, and send Joy the disputed ones. It is only useful if the
label is wrong clearly less often where they agree. Joy has already judged 122 pairs (29 in one wavetrain, 93 not) on six maps: 13, 15 and 17 September and October 2024, 12Z.

## Setup, written before any vote was computed (`scripts/vote_triage.py`)

The label being checked is WAPER's graph at 0.030 m/s per km (`2026-12-25-wavetrain-rule.md`; not adopted). Votes on a pair of packets at one hour, "same wavetrain" or not:

- **Graph:** a chain of ridge–trough links of at least 0.030 m/s per km joins them. This is the label itself.
- **Envelope:** the total-band amplitude stays above 70% of the weaker peak along some path between them. (30% is the best valley depth in November; not retuned.)
- **Contours:** a chain of ridges and troughs that share a zero line of v joins them, whatever the gradient, using no ridge or trough that spans more than 15° of latitude
  (extrema of 20 m/s or more that the graph treats as one point).

A pair is *agreed* if all three votes are equal, otherwise *disputed*. An error is a pair where the label differs from Joy's reading.

**The triage works if all three hold:**
1. at most 5% of the agreed pairs are errors;
2. at least half of all pairs are agreed (otherwise it saves too little work);
3. the disputed pile holds more errors than an equally large pile of the closest pairs, and more than chance (p < 0.05). Chance: the packets of each map are shuffled
   before the disputed flags are laid on them, 10 000 times, which keeps the pile's size and its dependence between pairs that share a packet.

**Known beforehand:** the label's 15 errors (11 missed, 4 wrongly joined), and that joining across 30% valleys, with chaining and a 12 h window, joined 54 of October's 65 "other" pairs. So the
envelope is expected to say "same" too often, which threatens criterion 2. October also chose the 0.030, which flatters the label there.

## Artifacts

`votes.csv` in `datasets/figures/2026-12-25-september/` and `2026-12-24-october/`, scores in `2026-12-25-september/triage.txt` (git-ignored).
Rules committed in `2b55d83`, before the script was run.

## Findings

### It passes all three marks, mostly by confirming "not the same wavetrain"

| | Pairs | Label wrong |
|---|---|---|
| Agreed | 73 (60%) | 2 (2.7%) |
| Disputed | 49 (40%) | 13 (27%) |

Reviewing the 49 disputed pairs finds 13 of the 15 errors; reviewing the 49 closest pairs finds 9; shuffled packets give 7.1 on average (p = 0.003). The marks did not ask
whether 13 is significantly more than 9, and that was not tested.

### Limits

- **Almost no joins are confirmed.** The label joins 22 pairs; the votes agree on 4 of them (all right) and dispute 18 (4 wrong). The other 69 agreed pairs are "not the same".
- **The agreed pile is not proven to be under 5%.** 2 of 73 is compatible with about 0.3–10% (binomial 95%, treating pairs as independent, which they are not).
- **Both errors left over share one packet:** 12 on 15 September (7-12 and 11-12, 5800 and 6900 km apart). All three votes miss that train. They share the same v.
- **October** chose the 0.030 threshold, and 12 of the 13 errors caught are there. September has one caught and two missed.

### What each vote adds (post hoc, same pairs)

| Votes | Disputed | Errors caught (closest pairs, same number) | Agreed pairs wrong | Agreed joins, wrong |
|---|---|---|---|---|
| graph + envelope | 36 | 10 (8) | 5.8% | 14, 3 |
| graph + contours | 20 | 4 (5) | 11% | 6, 0 |
| all three | 49 | 13 (9) | 2.7% | 4, 0 |

The envelope finds the missed joins (9 of the 11) and the contours all 4 wrong ones (3 of them alone):
every wrong join passes through a ridge or trough longer than 15° of latitude. The contour vote is strict: it
supports only 6 of Joy's 29 pairs.

### What it means for years of data (arithmetic from the numbers above, not a test)

- These maps have about 20 pairs each. One map a day is about 7400 pairs a year, of which about 3000 would be disputed: too many to review, so the disputed pile has to be sampled too.
- For estimating the overall error rate, sampling the two piles separately needs about 30% fewer reviews than sampling pairs at random, if the error rates above hold.

## Decisions

None by Joy yet. No default, bar or rule changed.

## Next

Proposed: use the votes to choose what is sampled, not to certify labels. Judge a sample from both piles, on days spread over April–November 2024, blind to the votes.
