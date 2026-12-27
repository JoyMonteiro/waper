# 2026-12-26: can whole ridges and troughs be followed, where single maxima could not?

Test 1 of `superpowers/plans/design/2026-12-26-ridge-trough-track-graph-design.md`. Joy approved the design, its marks and a trial outside the package ("All sounds good. Go ahead").
That lifts "do not build Design B's union graph" for this trial in `scripts/` only.

**Everything down to "Artifacts" was written before the first run on noise or ERA5, but committed only after it:** a lint error stopped the commit, and the runs in the same command went ahead.
Nothing in it was changed after the results were seen.

## Question

Single maxima of v last a median of 3 h, because they flicker inside a ridge. Does following the whole area that slopes up to each maximum give tracks long enough to build a graph on?

## Setup

- **Region:** the cells from which steepest ascent leads to one maximum of v (ridge) or −v (trough). Raw hourly 1° wind, no smoothing, no minimum strength; maxima at 20–80°N.
- **Join:** the regions of one hour are moved to the next with the motion vectors (300 km window). Two are joined if each is the one the other overlaps most, by area, with the same sign.
- **Gap:** the vectors carry the last region of an ended track for up to 12 h. It resumes, by the same rule, as a region that no running track took. No other setting.

**1a, synthetic.** S01 with 6 noise seeds; S07 (flicker depth 0.6, crest seeds 13, 25, 31) with 2 noise seeds each; hourly, 1°. Noise of 6 m/s rms with ERA5's zonal spectrum and memory
(the zoo's noise, at the top of its 3–6 m/s range). A region holds a true ridge or trough of 10 m/s or more if it contains its true position.

- **Mark:** of the joins that start on a true ridge or trough, **90%** end on the same one, in S01 and in S07 each.
- This mark does not punish breaks. So also reported, without a mark: how often a true ridge or trough is in the same track 1 h and 24 h later, and all numbers at 3 and 12 m/s.

**1b, ERA5, 12–18 October 2024.** Of the hours of tracks that ever reach 20 m/s, the share in tracks of 24 h or more. Only hours with a region count; hours in a gap do not.

- **Mark:** **60%** (single maxima: 29%), and more than with each of four sets of vectors taken from 2, 3, 4 and 5 days later in the same week (cyclic).
- The four sets keep the typical motion of the week and destroy the match with the hour. If only this second half fails, the design drops the vectors, and the 60% is judged without them.
- Also reported: no vectors, and no gaps bridged.

**Checked before the runs:** without noise, S01 and S07 give 100% on every number. A made-up ridge that moves at 124 km/h and vanishes keeps one track across 4 and 10 h, and starts a new one after 14 h.
The regions of one ERA5 hour match its maxima one to one.

If either part misses its mark, the design stops here.

## Artifacts

`scripts/follow_regions.py` (test 1), `scripts/region_gaps.py` (added after the result); output in `datasets/figures/2026-12-26-follow-regions/` (git-ignored).

## Findings

**Regions can be followed far better than points, and the marks are met except that the vectors do not help. But the ERA5 pass leans on bridged gaps, and beyond one or two missing hours those joins are no better
than chance.**

| Test | Mark | Result |
|---|---|---|
| 1a, joins on the same true ridge or trough, S01 / S07 | 90% | 99.5% / 99.2%; without vectors 99.6% / 99.3% |
| 1b, hours in tracks of 24 h or more | 60% | 76.4%; without vectors 77.8% |
| 1b, better than vectors of 2, 3, 4, 5 days later | yes | **missed**: 76.4% against 76.5, 76.4, 76.0, 75.7% |

As the design says for this case, the vectors are dropped.

**True ridges in the same track 24 h later** (no mark), without vectors, S01 / S07: 98 / 99% at 3 m/s of noise, 97 / 90% at 6, 79 / 74% at 12.

### The gaps (exploration after the result, no mark, no vectors)

| Longest gap allowed, missing hours | 0 | 1 | 2 | 3 | 6 | 11 |
|---|---|---|---|---|---|---|
| Hours in tracks of 24 h or more | 55.9% | 61.3% | 65.9% | 68.1% | 72.1% | 77.8% |

An ended region of 20 m/s or more was offered the new regions of a later hour, and, as the chance level, those 1, 2 and 3 days after that hour:

| Hours later | Finds a partner | By chance |
|---|---|---|
| 2 (one missing hour) | 26.5% | 15.6, 13.2, 11.5% |
| 4 | 14.8% | 15.0, 12.2, 10.9% |
| 7 | 17.6% | 14.8, 11.1, 10.2% |
| 12 | 16.4% | 15.5, 10.8, 9.5% |

- **1a could not warn of this.** At 6 m/s its scenes have 9 bridged gaps in all (8 without vectors). At 12 m/s, 61–68% of about 80 bridged joins are right, against 97% of all joins.
- **ERA5 has 2219 bridged gaps** in tracks that reach 20 m/s; 42% last 4 h or more. The maximum moves a median of 265 km across a gap.
- **While a track is missing, its last maximum lies in another region of the same sign 95% of the time.** So the ridge has usually not gone; its area has passed to a neighbouring maximum. This fits maxima merging
  and separating inside one ridge, but how often a point stays in the same sign without a gap was not measured.

**Scope:** one ERA5 week. The synthetic noise has no wavenumber above 15 and no real merging of ridges, so 1a is an easier test than ERA5.

## Decisions

None by Joy yet. Vectors are dropped by the rule agreed beforehand.

## Next

Proposed to Joy: allow one missing hour instead of 12 (61.3%, just above the mark, chosen after seeing the result), then test 2 on the synthetic scenes. Alternative: no bridging at all, one rule fewer, but 55.9%
is below the mark.
