# 2026-12-24 — tilted packets in the zoo; the field n ≥ 4, k ≤ 11

## Question

Does limiting v to total wavenumber n ≥ 4 and zonal wavenumber k ≤ 11 before the analytic signal in longitude
keep long and tilted packets while dropping short-wave noise? And, as Joy asked, what changes when the packets of
the zoo lean poleward and equatorward?

## Setup

- **Tilt in the zoo** (`d2e73e1`): a packet is turned about its centre by a random angle, positive when its axis runs
  poleward to the east. Its length, width and wavelength stay the same in degrees of arc, and its crests stay at right angles to
  the axis: the geometry of a stationary Rossby wave, whose energy travels along the wavevector.
  The centre keeps its latitude and speed; the packets lean but do not drift poleward or equatorward.
- Angles are normal with mean 0 and sd 27°, cut at 60° and where the axis would leave 15–80°N
  before the envelope has halved. Merging pairs stay upright, as do packets that would come close to another. Of the 424
  packets drawn for seeds 0–99, 123 are upright, 59 lean ≥ 20° poleward and 63 ≥ 20° equatorward.
- **Calibration of the 27°, before any tracker ran** (`scripts/calibrate_zoo_tilt.py`): the direction of the
  wavevector averaged over 800 km, measured in the same way in ERA5 (25–70N, April–December 2024) and in the zoo.
- Nothing else about the packets changed, nor any scene outside the zoo. No bar was changed.
- Fields: `PYTHONPATH=.:scripts python scripts/probe_hybrid_band.py`. Trials, outside the package.
- Baselines at `d2e73e1`; the sealed zoo was not run.

## Artifacts

`benchmarks/baselines/*`; `datasets/figures/2026-12-24-hybrid-band/{packets,untilted-zoo,tilted-zoo,april,tilt-calibration}.txt`
(git-ignored).

## Findings

**1. Waves in ERA5 lean, and the zoo's did not (measurement).** Half of the 16–84% range of the angle:

| ERA5 | months | zoo, upright | zoo, sd 20° | zoo, sd 30° |
|---|---|---|---|---|
| 19.0° | 15.2–22.6° | 6.5° | 15.7° | 20.7° |

The match is at 27° (19–34° for single months). ERA5 also leans equatorward on average: median −5°, and −14° at
25–40°N, 0° at 55–70°N. The zoo has mean 0 at all latitudes.

**2. The field n ≥ 4, k ≤ 11 does not solve the problem.** It is between the other two in every respect:

| | zonal, k 3–11 | n ≥ 4, k ≤ 11 | total band, n ≥ 4 | monogenic (default) |
|---|---|---|---|---|
| zoo with tilts: IDF1 (≥ 0.85) | 0.81 | 0.75 | 0.62 | 0.61 |
| track POD (≥ 0.90) | 0.90 | 0.90 | 0.87 | 0.78 |
| track FAR (≤ 0.20) | 0.14 | 0.14 | 0.25 | 0.14 |
| judged scenes passed, of 56 | 48 | 42 | 44 | 39 |
| 30 m/s packet tilted 60° | 17.8 m/s | 25.1 m/s | 27.3 m/s | 27.5 m/s |
| 35 m/s packet, wavenumber 4 at 50°N | 28.5 m/s | 32.7 m/s | 32.7 m/s | 28.5 m/s |
| April 2011: strong extrema with amplitude below half of v | 27% | 19% | 7% | 6% |

(Track POD of the zonal field is 0.898, a miss by a hair.) Upper limits of 9 and 13 give IDF1 0.79 and 0.70. The
field also weakens wavenumber-9 packets to 29 of 35 m/s, and misses both S07 (7 variants) and S13 (3).

**3. Tilt makes the zoo harder for every trial field, and the zonal field loses the most detection.**

| IDF1 / POD | upright zoo | tilted zoo |
|---|---|---|
| zonal, k 3–11 | 0.85 / 0.93 | 0.81 / 0.90 |
| n ≥ 4, k ≤ 11 | 0.80 / 0.94 | 0.75 / 0.90 |
| total band, n ≥ 4 | 0.66 / 0.90 | 0.62 / 0.87 |
| monogenic | 0.62 / 0.80 | 0.61 / 0.78 |

Share of packets found, tilted zoo: zonal 0.92 for tilts below 20°, 0.89 poleward and 0.77 equatorward;
n ≥ 4, k ≤ 11 0.92, 0.89 and 0.84. There are only 47 and 44 scored packets in the two tilted groups, so
one packet is 0.02 and the difference between poleward and equatorward is within the noise.

**4. Over the bands tried, one gain is always paid for with another (fit, development data).** Bands that keep tilted packets let in
more noise and break more packets; bands that hold packets together lose tilted ones.

**5. Baselines, upright zoo (`14ec2ad`) → tilted zoo.** Scenes outside the zoo score identically: 22, 24 and 42 of 59 pass, G1
holds and G2 fails.

| development zoo, 314 packets | IDF1 | track POD | track FAR | surplus |
|---|---|---|---|---|
| legacy | 0.65 → 0.64 | 0.59 → 0.56 | 0.02 → 0.01 | 101 → 104 |
| legacy, `visualize` settings | 0.70 → 0.67 | 0.63 → 0.57 | 0 → 0 | 107 → 105 |
| packets (default, monogenic) | 0.62 → 0.61 | 0.80 → 0.78 | 0.14 → 0.14 | 322 → 316 |

Worst metamorphic agreement (bar 0.95): legacy M1 0.74, M2 0.57, M3 0.78, M4 0.85, M6 0.82, others pass; packets
M1 0.83, M2 0.43, M3 0.79, M5 0.65, M6 0.80, others pass.

## Limits

- The packets lean but do not travel in latitude, and the mean equatorward lean at low latitudes is left out.
- The noise spectrum was fitted when the packets were upright and was not refitted. Leaning lowers their zonal
  wavenumbers slightly; `test_zoo_has_the_zonal_spectrum_of_era5` still holds.
- The metamorphic suite was not run on the trial fields.

## Decisions

- Tilted packets in the zoo: Joy. The geometry and the calibration are choices made here.
- Zoo scores before `d2e73e1` cannot be compared with later ones.

## Next

Joy: the field. More bands are unlikely to help (Finding 4). What the bars now miss is mostly surplus tracks, one packet
in several pieces, which the markers and the linking may be able to repair; that was not tried.
