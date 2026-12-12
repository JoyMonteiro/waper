# 2026-12-12 — data audit before Gate G0 (tracking reset Task 0.4)

## Question

Plan §7 Task 0.4: what do the `_abs_` files hold; what is the time axis of `validation.nc`;
and can one loader give northern- and southern-hemisphere slices of every file on one grid?

## Setup

- Loader: `waper.io.fields.load_v` (tests: `tests/io/test_fields.py`). It renames
  `valid_time` → `time`, squeezes `pressure_level`, wraps longitude to [0, 360), sorts
  latitude descending, selects hemisphere and time window before reading, and block-averages
  4 × 4 counted from the North Pole, reading 24 steps at a time.
- Sealed and G0 data were read for metadata only, with three exceptions stated where they occur.

## Artifacts

None beyond the loader and this log.

## Findings

**1. `event_winds_abs_{1,2}.nc` hold signed `v`, not |v|.** Both usable for tracking.

| file | min | max | share < 0 | mean | level | step | grid |
|---|---|---|---|---|---|---|---|
| `_abs_1` (holdout) | −63.2 | 64.2 | 50.0% | 0.00 | 300 hPa | 6 h | 1°, 90…0°N (91 rows), lon 0…359 |
| `_abs_2` (development) | −69.2 | 62.0 | 50.4% | −0.04 | 300 hPa | 6 h | same |

No `units` attribute; magnitudes are m/s. Reading `_abs_1` for these four statistics was the
check the plan asked for; nothing else was computed on it. What `_abs_` stands for is not
recorded anywhere in the repository.

**2. `validation.nc` is Jan–Feb and Dec 2024, not Jan–Mar.** 2184 hourly steps:
2024-01-01T00 … 2024-02-29T23 (1440 steps, no gaps) then 2024-12-01T00 … 2024-12-31T23
(744 steps). Plan §5.4 and §11 (and earlier notes) describe it as Jan–Mar with "a stray December
step"; that is wrong. Consequences for the splits of plan §5.4:

- The holdout row "`validation.nc` NH, March 2024" names data that does not exist.
- `validation.nc` SH holds Jan–Feb and Dec 2024 (sealed either way).
- `validation.nc` NH December 2024 duplicates ERA5 December 2024, which is development data.

Gate G0 uses NH January 2024, which exists, so G0 is unaffected. **What replaces the March
holdout is Joy's decision** (for example NH December 2024 moved from development to holdout,
or NH February 2024). Nothing has been moved.

**3. One grid for every file.** `load_v(..., coarsen=4)` on the 0.25° files gives exactly the
grid of the 1° ERA5 monthly files (latitudes 89.625 … −89.375, longitudes 0.375 … 359.375):
checked for `validation.nc` NH, SH and global against `v300_202404.nc`, coordinates only.
NH slices are 89.625 … 0.625 (90 rows), SH −0.375 … −89.375 (90 rows). `forecast_bust_hourly.nc`
(longitudes −180 … 179.75, 0–90°N) lands on the same NH grid. The 1° `event_winds_abs_*` files
are on whole degrees and are not block-averaged (`coarsen=None`).

Data read for the grid check: one time step (2024-01-01T00) of `validation.nc`, NH and SH,
block-averaged in memory; no value was printed or inspected. An earlier version of the check
began reading all of `validation.nc` because coarsening a non-dask array loads it whole (dask
is not installed); it was stopped after about two minutes with nothing printed, and the
loader now reads only its selection.

## Decisions

- `load_v` blocks are counted from the North Pole in both hemispheres, so `validation.nc`
  joins the ERA5 1° record without regridding (an earlier draft mirrored the NH grid, which
  put the SH 0.25° off that record).

## Next

Joy: choose the replacement for the March 2024 holdout. Then Gate G0.
