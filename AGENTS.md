# Instructions for coding agents working on WAPER

WAPER identifies and tracks Rossby wave packets (RWPs) in the upper-tropospheric meridional
wind `v`. The project owner is Joy. This file holds the working rules that are not obvious
from the code. Read it before doing anything else, and read the files it points to before
proposing changes.

## Where things stand (2026-12-24)

- **Branch:** `feat/group-tracking`. `main` is the integration branch.
- **Current plan:** `superpowers/plans/design/tracking_reset_plan.md`. Joy approved it on
  2026-11-14 (§9 records the decisions); its amplitude-field choices were amended on 2026-12-12.
  It supersedes Design A (`graph_native_group_tracking_plan.md`), Design B
  (`union_graph_group_tracking_plan.md`) and `implementation/2026-08-13-graph-native-group-tracking.md`.
  Do not work from those.
- **Done:** Phase 0 and Gate G0 (passed 2026-12-12; `monogenic` stays the default), Phase 1 up to
  Gate G1 (passed 2026-12-23 on the second run, after hardening S07; reviewed by Joy). Logs:
  `datasets/experiments/2026-12-12-{envelope-marker-probe,data-audit,gate-g0}.md`,
  `2026-12-23-legacy-scorecard-gate-g1.md`.
- **Waiting on Joy:** the draft amendment on marker relocations
  (`2026-12-13-amendment-draft-relocations.md`); the verdict on the Task 0.3 figures; what
  replaces the March 2024 holdout (`validation.nc` has no March; see the data-audit log).
- **Stopped at Gate G2 (failed 2026-12-23):** Phase 2 is built (`Waper.track_packets`,
  `waper/tracking/packets/`), but the default monogenic amplitude dips between crests and breaks
  packets. Do not start Phase 3. Waiting on Joy: which amplitude field to use, and the S07/S13 conflict.
  Log: `2026-12-23-packet-tracker-gate-g2.md`. The Phase 2 sealed-zoo run is unused.
- **The zoo changed twice on 2026-12-24 (Joy's decisions), baselines re-run:** ERA5-like noise and tilted
  packets. Zoo scores from before `d2e73e1` cannot be compared with later ones. No amplitude field tried
  meets the zoo bars on it. Logs: `2026-12-24-zoo-noise-recalibration.md`,
  `2026-12-24-hybrid-band-tilted-zoo.md`.
- **Benchmark:** `python -m benchmarks.run --help`. Scenes are frozen in `benchmarks/scenarios.yaml`
  and bars in `benchmarks/bars.py`; committed scorecards are in `benchmarks/baselines/`.
  Changing a scene means re-running the baselines. `--sealed-zoo` was used once for Phase 1.
- **Can run in parallel, in its own worktree:** the packet annotation app,
  `superpowers/plans/implementation/2026-11-14-annotation-app.md`. It is needed only at
  Phase 4.3 and touches different files from Phases 0–1.
- **Not yours unless Joy asks:** the broken `RWPExplorer` (`waper/interface/explorer.py`).
  `scripts/diag_explorer_repro.py` reproduces it headlessly; the fix has been handed off separately.

## Read before proposing anything about tracking

1. `assessments/README.md`: the **do-not-retry register**. Read it before proposing any fix to
   tracking continuity or RWP over-extension. Approaches in it have been tried and rejected for
   stated reasons; do not re-propose them.
2. `tracking_reset_plan.md` §7 "Rules for the implementer". In short:
   - Do not retune the legacy tracker. It is the benchmark baseline.
   - Do not change identification defaults.
   - Do not build the streamline (flowline) Hilbert transform, Design A's profile fit or
     Design B's union graph.
   - **Never move a bar after seeing a result.** Record the miss and ask Joy.
   - If a gate fails, stop at the gate and write the assessment entry. Do not carry on to see
     whether it sorts itself out.

## Sealed data: do not open, plot or score

- Everything dated **2025-01-01 or later** (the ERA5 files in `datasets/era5_300hPa/`). Sealed
  until Gate G4.
- The **southern hemisphere of `validation.nc`**. Sealed until Gate G4.
- Synthetic zoo seeds **100–199**: never inspect individually. One pooled run per phase.
- **Unseen until Gate G0:** April 2011 outside Apr 12–18, and `validation.nc` NH January 2024.
  Phase 0 probes stay inside Apr 12–18 2011, including any padding for time smoothing.

## Environment and commands

- The conda environment `waper` (Python 3.12) is already activated. Run `pytest` directly,
  never `conda run -n waper pytest`. Integration runs that load data are marked `slow`.
- Before every commit: `pytest`, `ruff check .` and `mypy waper`. Line length is 100.
- SHTns 3.8 is installed (pip build against conda-forge `fftw`; it is not on conda-forge).
  `spharm` 1.0.9 is also present. New spherical-harmonic code uses SHTns; tests that need it
  skip when it is absent. `scripts/diag_riesz_examples.py` shows the SHTns calls in use.
- NumPy must stay below 2.5 (numba, used by datashader, refuses it; `pyproject.toml` pins it).
  The `ImportError` this caused in `tests/interface/test_explorer.py` was fixed on 2026-12-23. If
  it returns, look for a conda and a pip copy of NumPy installed over each other.
- Data files are git-ignored and large (`validation.nc` is 3.9 GB). Never commit data, and do not
  start new downloads unasked. In particular, do not restart a Copernicus CDS download.

## Data facts

- Every file in `datasets/` holds the single variable `v` (m/s). Nothing has `u` or `z`.
- `forecast_bust_hourly.nc`: all of April 2011, hourly, 0–90°N, 0.25°. Time coordinate `valid_time`.
- `validation.nc`: 2024, hourly, global, 0.25°: Jan 1 – Feb 29 (1440 steps) and Dec 1–31
  (744 steps); there is no March. Time coordinate `valid_time`, singleton `pressure_level`.
  See `datasets/experiments/2026-12-12-data-audit.md`.
- `event_winds_abs_{1,2}.nc`: signed `v` despite the name, 300 hPa, 6-hourly, 1°, 0–90°N.
- Load any of these with `waper.io.fields.load_v`: it selects the hemisphere before reading
  and its `coarsen=4` grid is the grid of the 1° ERA5 files.
- `datasets/era5_300hPa/1deg_hourly/v300_YYYYMM.nc`: v at 300 hPa, hourly, global, Apr 2024 –
  Jun 2026, 1° block means. Mostly sealed (see above).
- Project convention for going to 1°: `coarsen(latitude=4, longitude=4, boundary="trim").mean()`.
  Area-average, do not subsample.

## Where to record work

- **`datasets/experiments/YYYY-MM-DD-<slug>.md`**: the quantitative record of a run or sweep.
  Sections: Question / Setup / Artifacts / Findings / Decisions / Next. Numbers over prose.
  Add each new entry to the index in `datasets/experiments/README.md`.
- **`assessments/YYYY-MM-DD.md`**: Joy's judgement of identification and tracking quality.
  Sections: Verdict / Wins / Open problems / Ruled out / Next. Tag open problems as *tuning*
  (a threshold can fix it) or *structural* (the algorithm cannot express the answer). Record
  only judgements actually made; mark anything carried forward and cite its source. Promote
  every "Ruled out" item to the register in `assessments/README.md`.
- Raw figures and stdout logs go under `datasets/figures/` (git-ignored).

## Git

- Conventional commits with a scope, one commit per task, e.g. `probe(tracking-reset): ...`,
  `docs(assessments): ...`, `feat(feature-tracks): ...`.
- Commit only files that belong to the task. Leave unrelated working-tree changes alone
  (currently `datasets/download_era5.ipynb`, `scripts/download_era5_arco.py`, `example.png`).
- Do not push, open PRs or merge unless Joy asks.

## How Joy wants results explained

When a write-up argues *why* something happens (an experiment log, an assessment, a gate report):

- Before writing, state in up to three sentences: the mechanism or reduction that organises the
  result; the baseline it departs from and why the baseline gives what it gives; what it predicts
  for the quantity Joy cares about, with a test that could fail. If you cannot, report the work
  as exploration, not as an argument.
- Lead with the finding, not the order in which the work was done.
- Few numbers, in physical units (m/s, km, hours, degrees), each next to the claim it tests.
- Write expressions out in full rather than coining symbols the reader must remember. Define
  every test by what it does (what the surrogate keeps and what it destroys).
- Label each result as a mechanism, an identity (true by construction), a fit or a conjecture.
- A weak correlation is not an argument: state the variance explained. Test a property with
  surrogates before naming it as the mechanism. Do not attribute by conditioning on the outcome.
- Say "in this case" or "in this model" when a result has not been shown to carry over, and
  state plainly what stays unexplained.
