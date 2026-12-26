# 2026-12-23 — the packet tracker and Gate G2 (fails)

> Zoo and metamorphic numbers here are from before the zoo's noise was recalibrated on 2026-12-24
> (`2026-12-24-zoo-noise-recalibration.md`). The scorecards of this gate run are at commit `9244413`.

## Question

Plan §7, Phase 2 and Gate G2: does the packet tracker, with the defaults of plan §4.3, meet the
synthetic and synthetic-metamorphic bars of §6?

## Setup

- Tracker: `Waper.track_packets` (Tasks 2.1–2.4, `c6e95f3`; scorecards regenerated at `e0310aa` with
  identical numbers, to take an absolute path out of an error message): monogenic amplitude (total
  wavenumber 4–24), T21 and 24 h smoothing, floor 14 m/s, persistence 5 m/s.
- Benchmark: scenes and bars as committed at Gate G1. No bar and no scene was changed.
- Commands: `python -m benchmarks.run --tracker packets --suite {synthetic, metamorphic, real-dev}`;
  `PYTHONPATH=. python scripts/probe_amplitude_ripple.py datasets/figures/2026-12-23-gate-g2`.
- Development data only: zoo seeds 0–99, April 12–18 2011 and the real-dev windows. **The sealed
  zoo was not run**: the gate had already failed on the development scenes.

## Artifacts

- `benchmarks/baselines/packets{,-metamorphic,-real-dev}.{json,md}`: the gate run.
- `datasets/figures/2026-12-23-gate-g2/`: `stdout.txt`, `table1–4.csv`, `ripple.png` (git-ignored).

## Findings

**G2 fails: 42 of 59 judged scenes pass (legacy: 22), and five of the eight metamorphic properties
miss.** The main cause is the amplitude field, not the linking.

| development zoo, 314 packets | legacy | packets | bar |
|---|---|---|---|
| IDF1 | 0.63 | 0.69 | ≥ 0.85, **miss** |
| track POD | 0.58 | 0.82 | ≥ 0.90, **miss** |
| track FAR | 0.01 | 0.09 | ≤ 0.20 |
| packets never found | 50 | 1 | |
| weld rate | 0.12 | 0.01 | |
| surplus tracks | 103 | 281 | |

The §6 zoo bars are defined on the sealed seeds; here they are applied to the development seeds.
Missed scenes: S04, S07 (7 of 10), S10, S14, S15, S18, S19 (2 seeds), S29, S32, S34 at 1° and 1 h.
Metamorphic worst cases (bar 0.95): M1 0.82, M2 0.36, M3 0.85, M5 0.71, M6 0.81; M4, M7, M8 pass.

**1. The monogenic amplitude rises and falls with the phase of the wave when the packet is long
and narrow (mechanism).** At a crest the whole wave is in v. A quarter wavelength on, v is zero and
the amplitude rests on the gradient term, which weights each harmonic by its zonal wavenumber over
its total wavenumber. A narrow packet needs meridional structure, so that ratio is below one and
the amplitude dips there. The null is a zonal analytic signal, where the ratio does not enter. For
a steady wave of 30 m/s everywhere along its axis, after T21 (table 1):

| zonal wavenumber, half-width at half height | monogenic | zonal (k 3–11) |
|---|---|---|
| 4, 10° | 23.3–30.1 m/s | 29.9 m/s |
| 5, 10° | 24.7–30.2 m/s | 29.9 m/s |
| 7, 10° | 27.8–28.8 m/s | 29.9 m/s |
| 4, 14° | 25.4–30.2 m/s | 30.0 m/s |

The dip repeats every half wavelength. At wavenumber 4 it is about 7 m/s, more than the 5 m/s of
persistence, so each crest gets its own marker. In S04, where energy moves east and crests drift
west, one packet becomes 7 nearly stationary tracks, one per crest (`ripple.png`). Plan §3.6 saw this ripple on
real data and left the check to this gate: S01 passes (group speed within 1%, but the marker
sways up to 6° about the centre), S04 fails.

**2. Changing only the field removes most of the misses.** Same markers, same linking. 56 scenes: the
three 0.25° variants, which pass in the gate run, were left out to save time.

| field | scenes | IDF1 | POD | FAR | surplus | still missed |
|---|---|---|---|---|---|---|
| monogenic, n 4–24 (default) | 39/56 | 0.69 | 0.82 | 0.09 | 281 | see above |
| monogenic, n 6–24 | 41/56 | 0.72 | 0.82 | 0.02 | 260 | |
| monogenic, T12 instead of T21 | 42/56 | 0.81 | 0.89 | 0.07 | 134 | |
| zonal, k 3–11 | 48/56 | 0.92 | 0.95 | 0.06 | 44 | S13 (5), S14, S15, S29 |
| zonal, k 3–24 | 45/56 | 0.91 | 0.96 | 0.07 | 57 | S07 (7), S10, S14, S15, S29 |
| total band, n 4–24 | 44/56 | 0.82 | 0.96 | 0.16 | 86 | S07 (8), S10, S14, S15, S29 |
| total band, n 6–24 | 46/56 | 0.88 | 0.96 | 0.06 | 73 | S07 (7), S10, S14, S15 |

"Total band" is a trial that exists only in the probe script: limit v by total wavenumber, as the
monogenic field does, then take the analytic signal in longitude, as the zonal one does. It has no
ripple (29.9 m/s throughout) and keeps the monogenic field's indifference to tilt:

| | monogenic | zonal, k 3–11 | total band, n 4–24 |
|---|---|---|---|
| peak of a 30 m/s packet, axis tilted 60° | 29.7 | 19.4 | 29.6 |
| April 12–18 2011: extrema ≥ 20 m/s with amplitude below half of v | 6% | 27% | 7% |

It must fail for a wave whose crests run east–west, where v does not vary with longitude; that was
not tested. The zonal field also misses fewer metamorphic bars, but not all: worst cases M1 0.86,
M2 0.72, M3 0.91, M5 0.80. The total-band field was not run on them.

**3. In every run here, a field that keeps two packets apart also breaks one packet with a missing
crest.** Widening the zonal band from 3–11 to 3–15 or 3–24, with nothing else changed, makes all of
S13 pass and 7 of the 10 S07 variants fail. The gap between packets 1.5 widths apart (S13)
and the hole left by one suppressed crest (S07) are of similar size, so resolving one resolves the
other. If the rule is general, the choice of field cannot meet both bars and something in the markers or
the linking has to tell a gap that lasts from one that does not (conjecture; not tried).

**4. Persistence does not matter to S13.** All judged S13 variants pass at 2, 3, 4, 5, 6 and 8 m/s. Higher values
only trim false tracks (FAR 0.18 at 2 m/s, 0.03 at 8) while IDF1 stays at 0.63–0.71.

**5. Merges and splits are found but at the wrong time.** In S14 the merge is reported 14 h early,
in S15 the split 21 h late (bar 12 h). Every field tried misses both. On the zoo the event score is
0.03. Not explained; 24 h smoothing and T21 are candidates, not tested on the event times.

**6. Real development windows, no truth involved.** The share of steps faster than 60 m/s falls from
60% to 1% (April 2011) and from 72% to 2% (January 2024), with 10 and 15 tracks of 48 h or more against 1 and 1. Finding 1
means that smooth steps do not show that the tracks are whole.

## Decisions

- `marker_persistence` is frozen at 5 m/s, the plan's value (Task 2.5): the S13 curve does not choose
  between 2 and 8. The better IDF1 at 8 m/s was not used to pick it.
- No default was changed. The rule for flipping the field applied at G0 only, so it is Joy's to decide.
- The runs of Finding 2 were chosen after seeing the gate fail, on development scenes. They say what
  to try, not that it would pass a gate.

## Next

Stopped at G2. Joy decides the amplitude field, and what to do about S07 against S13. After that, a
new gate run, with the one sealed-zoo run of Phase 2 still unused.
