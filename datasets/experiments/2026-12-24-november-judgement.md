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

## Findings

18 packets of 24 h or more, of 27 tracks. Joy's judgement is awaited.
