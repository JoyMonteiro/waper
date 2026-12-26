# 2026-12-26: does the smoothed-energy patch make a weaker link threshold worth using? A blind test

**Stopped on 2026-12-26 before any of its days was tracked. Not run, no result.** Joy asked how the approach fares against "never filter early"; the patch is another early filter.

## Question

On pairs already judged, keeping a ridge–trough link only when both packets lie in one patch of smoothed energy removed most of the wrong joins that a lower threshold adds
(`2026-12-26-wavelength-smoothing.md`). That was found post hoc. Is the filtered rule better than the current one on new days?

## Setup (written before any of these days was tracked)

- **Current rule:** two packets are linked if the wind changes by at least 0.030 m/s per km between a ridge of one and a trough of the other.
- **New rule, frozen:** the same with 0.026 m/s per km, and both packets in the same patch: energy (amplitude² of the `total` trial field, 2.5°, 20–75°N) smoothed over 4200 km (full width at half maximum),
  same patch if going uphill from each leads to the same maximum.
- In both, packets joined by a chain of links are one wavetrain. Regions, ridges and troughs as in `2026-12-25-vote-triage.md`. Nothing else is tuned.
- **Maps:** 12Z on the 10th and 20th of April–November 2024 and on the 15th of April–August: 21 maps, none judged before. Packets as in `2026-12-25-blind-pairs.md` (five-day window, tracks of at least 24 h).
- **Questions:** all pairs on which the two rules disagree (at most 36, drawn at random if there are more), plus 10 that both join and 10 that both keep apart, seed 20261227, in random order within a map. Joy sees v and
  the numbered packets, not the pile, the rules or the patches.
- **Mark:** among the disagreed pairs Joy judges yes or no, the new rule is right in more than half (sign test, one-sided, p < 0.05). "No-ish" counts as no, "yes-ish" as yes; "unsure" is left out.
  - Fewer than 20 judged disagreements: undecided.
  - Mark missed: the current rule stays, since it is the simpler one.
- **Reported without a mark:** new joins right and wrong, dropped joins right and wrong, 0.026 without the patch on the same questions, and errors in the two agreed piles.

**What the old pairs suggest (counted before this test, on the pairs that suggested the rule):** the rules disagree on 34 of the 573 pairs of the 22 old maps. Joy had judged 10 of those, and the new rule is right in 4:
its extra joins are 3 right and 6 wrong, and the one join it drops was wrong. So the patch makes a low threshold less harmful, but against the current rule the old pairs do not favour it. A pass would be a surprise.

## Artifacts

`scripts/patch_link_test.py`; output in `datasets/figures/2026-12-26-patch-link-test/` (git-ignored).

## Findings

None. The days and the rule stay on record, so the test could still be run.

## Decisions

Stopped; the 0.030 rule stays as the comparison.

## Next

`superpowers/plans/design/2026-12-26-ridge-trough-track-graph-design.md`.
