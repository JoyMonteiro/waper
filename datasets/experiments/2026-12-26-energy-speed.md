# 2026-12-26 — do the packet tracks move with the wave energy or with the ridges and troughs?

## Question

Joy: *"the point has always been to track wave energy -- are we barking up the wrong tree here?"* and *"maybe we should first reliably track the energy, and then see what looking at it
together with the RWP field looks like?"* The tracked peaks of the 22 judged maps move east at a median of 8 m/s, which is nearer to a phase speed than to a group speed.

## Setup, written before the first run (`scripts/energy_speed.py`)

Everything is for 35–60°N, with the time mean of each month (each scene for the zoo) removed.

- **Energy speed, without tracks (main estimate):** v (zonal wavenumbers 4–15) is correlated with itself 48 h later, shifted eastward by a distance d. The correlation oscillates with d like a wave
  packet; the shift at which its *envelope* is largest, divided by 48 h, is the energy speed. It uses no amplitude field.
- **Second estimate:** the same with the square of the total-band amplitude (T21, no time smoothing) in place of v, and its largest correlation.
- **Speed of ridges and troughs:** the shift within 1500 km at which a ridge of the correlation of v with itself 12 h later lies (zero phase), divided by 12 h. (Its largest
  value is biased towards the energy speed: 8.5 instead of 6 m/s on a made-up wave. Changed after that check, before any run.)
- **Track speed:** eastward distance between the positions of one track 48 h apart, divided by 48 h; median, each pair weighted by the squared amplitudes at both ends, because the
  correlations are weighted in that way. Fields: total band (n 4–24, what Joy has judged), monogenic (default), zonal (k 3–11).
- **Place on the scale:** (track − ridges and troughs) / (energy − ridges and troughs). 1 is energy, 0 is ridges and troughs. **At least 0.75: the tracks follow the energy. At most 0.25: they follow
  ridges and troughs. Otherwise: in between.**
- **Zoo, development seeds 0–99:** the true speeds are known and drawn independently (energy 15–35 m/s, ridges and troughs 0–15 m/s). The estimates count only if they give the zoo's energy speed within
  20% and its ridge–trough speed within 2 m/s. For each packet followed for 48 h or more, track speed = a × true energy speed + b × true ridge–trough speed + constant: a = 1, b = 0 is a
  tracker of energy.
- **Real data:** ERA5, NH, April–November 2024, every 3 h (one month is repeated hourly).
- **Picture for Joy:** squared amplitude around the tracked peaks, from 72 h before to 72 h after, averaged over all peaks.

A track that ends within 48 h does not count here, although it may have ended because the energy moved on.

## Artifacts

`datasets/figures/2026-12-26-energy-speed/` (git-ignored): `score.txt`, `waves.txt`, `months.txt`, `figure.txt`, `around.png`, one pickle per scene batch and month.
`scripts/energy_speed_waves.py` was written after the first results (post hoc).

## Findings

**In ERA5 the total-band tracks move at a speed between that of the ridges and troughs and that of the energy. The energy itself is much slower than assumed: 12 m/s, not 15–35.**

35–60°N, April–November 2024. Ranges in brackets: whole months resampled.

| | Speed (m/s) | Place (0 ridges and troughs, 1 energy) |
|---|---|---|
| Ridges and troughs | 7.1 (6.3 to 7.7) | 0 |
| Tracks, monogenic (default) | 7.9 (7.4 to 8.8) | 0.17 (0.01 to 0.43) |
| Tracks, total band | 9.3 (8.5 to 10.3) | 0.44 (0.30 to 0.70) |
| Tracks, zonal | 10.9 (8.6 to 12.7) | 0.77 (0.38 to 1.23) |
| Energy | 12.0 (10.5 to 13.0) | 1 |

- **By the rule fixed beforehand:** monogenic follows ridges and troughs, total band is in between, zonal follows the energy. Only 5 m/s separate the two ends, so the places are uncertain; the ranges of monogenic and
  zonal overlap each other's limits.
- **The energy speed holds up in a second, independent way (post hoc).** The phase gained in 12 h by each zonal wavenumber gives its frequency; the change of frequency from one wavenumber to the next is the
  group speed: 11.5 m/s (10.4 to 12.3) over wavenumbers 4–15. Longer waves carry energy faster (about 14 m/s near wavenumbers 4–6, 8–10 m/s near 8).
- **The second estimate planned beforehand is unreliable.** Squared amplitude gives 11.0 m/s at 48 h, but 6.5 to 26 m/s in single months.
- **Zoo:** the energy speed is recovered (25.5 against 25.2 m/s). **The ridge–trough speed misses its limit:** 5.4 against 8.0 m/s with noise (limit 2 m/s; 8.3 without noise). So the zoo's places on the scale do not count.
  The fits to the known speeds do not use that estimate: a = 0.85 (0.74 to 0.95) for the total band, 0.90 (0.78 to 1.02) monogenic, 0.94 (0.84 to 1.05) zonal, and b within 0.06 of zero. On synthetic packets all three
  follow the energy.
- **Why ERA5 differs from the zoo is not established.** In the zoo energy moves 17 m/s faster than ridges and troughs, in ERA5 5 m/s.
- **A hint of handover (not tested).** Averaged over 4600 tracked peaks, the energy fades to 15% of its value after 48 h and 2% after 72 h along the track, while a second maximum of 10% appears 5200 km to the east at
  72 h, which is 20 m/s from the peak. It is positive in all eight months, but a largest value picked from a window always tends to be positive, so this needs a proper null.

**Limits.** All waves in the belt count, also slow ones that are not packets. December–March is not covered. Track speeds are for tracks that live 48 h. For October, hourly tracks move at 8.1 m/s
against 8.9 with 3-hourly data, so the real tracker may sit slightly nearer to the ridges and troughs than the table says.

## Decisions

None. No default, bar or scene has changed. For Joy: the zoo's energy speeds (15–35 m/s) are about twice those of April–November 2024.

## Next

Follow the energy itself: motion vectors from the squared amplitude, and one rule for continuing a packet ("B continues A if most of B's energy came from A"), tested on whether it carries a track across a
handover. Then overlay the ridges and troughs.
