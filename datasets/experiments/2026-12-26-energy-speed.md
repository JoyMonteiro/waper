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

## Findings

Not run yet.
