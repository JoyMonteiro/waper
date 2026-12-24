# 2026-12-24 — do Joy's wave packets rank above the rest? A test on 12–18 November 2024

## Question

In April 2011 strength separated three packets Joy finds reasonable from three that look least like RWPs, and separated them better
with cos(latitude) applied to the finished tracks (`2026-12-24-zonal-vs-total-band-april.md`, finding 5). That was found
by looking. Does it hold in a week not used for it?

## Rules, written before the week was tracked or plotted

- **Week:** 12–18 November 2024, the calendar days of the April case, not chosen by looking.
  `v300_202411.nc`, NH, 1°, hourly. Its spectrum has been used before (zoo noise and tilt); no tracker or map has.
- **Packets:** all total-band (n 4–24, unweighted) tracks of 24 h or more, `Waper.track_packets` defaults.
- **Judgement:** Joy says of each number: RWP, not an RWP, or unsure. Unsure is left out of the scores and reported.
- **Blind:** numbers go by start time, then longitude. The movie shows v and the tracks, without amplitude, and
  the strengths are not printed or reported before Joy answers.
- **Main score:** median over marker hours of (smoothed amplitude × cos φ / cos 45°). The probability that a packet called RWP
  scores higher than one that is not (ties count half). **Supported** if it is at least 0.75 with a one-sided permutation p below 0.05;
  otherwise not supported.
- **Beside it, not deciding:** the same for the unweighted strength; both for packets with a median latitude below 60°N only, because the
  weight contains Joy's view of the pole; and which packets the zonal field loses, cuts short, breaks or keeps.
- No threshold is set from the result.
- **Power:** if fewer than three packets fall in either group the test cannot decide, and that is the result.

## Artifacts

`PYTHONPATH=.:scripts python scripts/november_judgement.py track|movie OUTDIR`; output in
`datasets/figures/2026-12-24-november/` (git-ignored): `judge.mp4` (sent to Joy), `track.txt` (when and where), and `tracks.pkl`,
`hours.csv`, `fates.csv`, which hold the strengths: **do not open these before Joy has answered.**

`scripts/november_links.py OUTDIR` (output `links.txt`, `links.csv`; `links_thresholds.txt` is a count made from `links.csv`),
written after Joy's answer. It prints ratios, not strengths.

## Findings

18 packets of 24 h or more, of 27 tracks.

**1. Joy's reading (2026-12-24).** *"4-5 seems like the same two or that 4 merges with 5. 2,3,7,8 appear to be part of the same wavetrain,
joined by 9,13 later. Actually 2 seems to join the larger train soon after the start. 11, 10, yes, and again seem to be one wavetrain.
1, 6, unsure. 13, 15, yes, weak ones."* Joy did not mention 12, 14, 16, 17 and 18.

**2. The test cannot decide yet, by its own rule.** 11 numbers are read as RWPs, 2 are unsure, and none was called "not an RWP".
Silence on the other 5 is not counted as "no". The strengths remain unopened.

**3. The tracker's unit is smaller than Joy's.** The 11 numbers are 4 objects to Joy: 4–5, 2–3–7–8–9–13, 10–11, and 15. The total band has
one marker per amplitude maximum, and a wavetrain has several (measurement, pairs of markers present at the same hour):

- 4 and 5 exist together for 120 h, 3500 km or more apart. 4 ends on 16 Nov at 22Z without reaching 5.
- Neighbours in the long train (3–8, 8–9, 7–8, 2–9, 9–13) are 3150–3950 km apart (medians), with an amplitude between them
  that is 67–82% of the lower maximum. The tracker separates two maxima as soon as the lower one stands 5 m/s above the valley.
- 10 and 11 are different: 8400 km apart, with a valley of 59%. Marker 5 lies between them in longitude.

**4. Ignoring shallow valleys does not reproduce Joy's groups (post hoc; 8 pairs in one group, 9 in different groups, within 5000 km).**

| Valleys ignored if shallower than | marker pairs joined, same group | marker pairs joined, different groups |
|---|---|---|
| 20% | 0.36 | 0.12 |
| 30% | 0.63 | 0.36 |
| 40% | 0.86 | 0.59 |

A level that joins most of a train also welds different ones, such as 4 with 7 or 3 with 4.

**5. The zonal field does not give Joy's objects either.** It has no paired marker (1500 km) for 3, 9, 10 and 13 at any hour, all of which Joy counts,
and four different tracks along 4 and 5.

## Limits

- One week and one reader. The hours of a pair are not independent, so the shares rest on 17 pairs.
- The groups were read from v alone, over time. The valley ratio uses one instant of the smoothed amplitude.
- S13 is not contradicted: its judged variants have valleys of 50% or more, deeper than those inside the long train.

## Decisions

None.

## Next

- Joy: is the object to track the wavetrain, or the single maximum with the wavetrain as a label on top?
- Joy: 12, 14, 16, 17, 18: RWP or not? The strength test needs at least three packets that are not.
- Conjecture to test if the wavetrain is wanted: members of one train share a carrier, so the crests between their markers alternate at a
  steady spacing, and those between different trains do not.
