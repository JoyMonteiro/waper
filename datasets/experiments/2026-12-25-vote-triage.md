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
