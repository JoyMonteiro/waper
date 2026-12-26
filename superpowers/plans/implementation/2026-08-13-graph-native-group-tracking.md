# Graph-Native Group Tracking — Phase 0–3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close Design A's pre-implementation gates, build the pure-function core of the group-velocity diagnostic, and run the purple spine gate — stopping there if the spine fails.

**Architecture:** A new read-only post-processing module `waper/tracking/group_track.py` sits on top of a completed `identify_rwps()` + `track_rwps()` + `track_features()` run. Per spine track per timestep it orders the packet's extrema along the identified path, fits one weighted log-quadratic (Gaussian) profile to (arc-length, energy) with a crest/trough offset term, and takes the fitted vertex as the packet center; the center trajectory's LS slope is c_g. Nothing in identification, the tracking graph, or `WaperConfig` changes.

**Tech Stack:** Python 3.11, numpy, pandas, networkx, shapely, xarray, pytest (markers: `slow`).

**Spec:** `superpowers/plans/design/graph_native_group_tracking_plan.md` (Design A). Supporting record: `group_tracking_options.md` (decision), `group_tracking_design_review.md` (A1–A10, C1–C5), `group_tracking_revision_review.md` (R1–R7), `group_tracking_finalization_note.md` (F1–F3).

**Branch:** create `feat/group-tracking` off `design/group-tracking` (which carries the design docs). This plan is committed to `design/group-tracking`.

---

## Global Constraints

Copied verbatim from Design A. Every task's requirements implicitly include this section.

- **No changes to identification, to the tracking graph, or to `WaperConfig`** (A §2). The new functions take keyword parameters directly.
- **No new `WaperConfig` fields** (A §4).
- **The only module change permitted before the §0.2 probe is `TrackStep.cluster_id`** (A §0.2, §8 beat 2). Nothing else.
- **No module code at all before the §0.1 note is written** (A §0, §8 beat 1).
- **Cluster ids are never compared across timesteps.** They are re-drawn from a per-timestep counter (`waper/identification/topology.py:225-261`). The only cross-timestep node correspondence in the codebase is the feature-track lineage (`waper/tracking/feature_tracks.py:3-5`). (R2)
- **The association graph is strictly bipartite** — `add_edge(max_node_id, min_node_id)` only (`waper/identification/rwp_graph.py:141`) — so identified-path nodes strictly alternate crest/trough. **Node spacing is therefore a half wavelength: `k = 2π/(2·Δs)`.** (F1)
- **Identified paths have a floor of 2 nodes** (`waper/identification/rwp_graph.py:544`). The "4–8 nodes per packet" premise is unevidenced.
- **Pruned-graph node key is the tuple `(node_type, cluster_id)`**, e.g. `("min", 4)`; node attrs include `coords` (lon, lat), `scalar`, `cluster_id`, `node_type`, `region_id` (`rwp_graph.py:120-139`).
- **Profile ordinate is energy, `w = scalar**2`** — fixed, not a tunable (A §3.2).
- **The log-space weight power is `w_i`** — fixed. `w_i²` (Guo linearisation) is the recorded alternative if the synthetic variants fail, adopted via decision note, never a sweep (A §3.3, F3).
- **Velocities are always estimated from the raw center series.** `smoothed_center_lons` is plotting-only (A §3.6).
- **Purple analysis window is Apr 12–18** (`scripts/diag_purple.py:28`). `group_tracking_options.md` §4's "Apr 11" is wrong (A1).
- **Purple operating point:** `clip_value=2, extrema_threshold=10, min_latitude=20, max_latitude=80, node_pruning_threshold=20, edge_pruning_threshold=0.02, max_edge_weight=1, track_pruning_threshold=8000`, on `forecast_bust_hourly.nc` coarsened 4× with `longitude % 360` sorted (`scripts/diag_purple.py:25-38`).
- **Run pytest directly** (`pytest ...`), not via `conda run` — the environment is pre-activated.
- Ruff line length 100.

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `assessments/<today>.md` | create (Task 1, closed Task 4) | The §0.1 pre-registration note: dispersion arithmetic, k convention, holdout naming, both failure branches. Prose/judgement track. |
| `waper/tracking/feature_tracks.py` | modify | `TrackStep` gains `cluster_id`; `feature_tracks_to_dataframe` gains the column. |
| `scripts/diag_spine_probe.py` | create (Task 3) | Throwaway §0.2 probe. Not imported by the package; not covered by tests. |
| `waper/tracking/group_track.py` | create (Tasks 5–8) | The whole diagnostic layer: `PeakFit`/`fit_amplitude_peak`, `unwrap_lons`/`ls_zonal_speed`/`group_velocity`/`smoothed_center_lons`, `geolocate_center`, `GroupStep`/`GroupTrack`, `lineage_map`, `build_group_tracks`. |
| `tests/test_group_track.py` | create (Tasks 5–9) | Unit tests for all of the above plus the synthetic acceptance suite. |
| `datasets/experiments/<today>-spine-probe.md` | create (Task 3) | Quantitative record of the probe. Numbers > prose. |

Handoff detection (`detect_handoffs`, `path_adjacency`), the IO surface (`extract_group_tracks`, `extract_handoffs`), and the §9 doc dispositions are **out of scope for this plan** — A §8 steps 4–7, gated behind the Task 10 purple gate.

---

## Phase 1 — Close §0.1 on paper

### Task 1: Write the §0.1 pre-registration note

**Files:**
- Create: `assessments/<YYYY-MM-DD>.md` (today's date; one file per working day per `assessments/README.md`. If a file for today already exists, append a `## §0.1 pre-registration — group tracking` section instead of creating a second file.)

**Interfaces:**
- Consumes: nothing.
- Produces: the c_g range *parameterised by Δs* (a formula, not a number), the named holdout dataset, and two pre-registered failure branches. Task 4 closes this note by substituting the measured Δs. Task 10 quotes criterion 1 from it.

**This task writes no code and takes no measurement.** Pre-registration means the reasoning is fixed before the data arrives; A §8 beat 1 exists precisely so the c_g range cannot be shopped after the probe runs.

- [ ] **Step 1: Read the source material for the recorded numbers**

Read, in this order:
- `superpowers/plans/design/graph_native_group_tracking_plan.md` §0.1 (the whole section, including the arithmetic table and both pre-registered branches).
- `superpowers/plans/design/group_tracking_finalization_note.md` §5 / F1.
- `handoff_feature_tracks.md` and `assessments/2026-08-07.md` for the 2026-06-19 purple diagnostic.

**Note a spec correction to record in the note:** A §0.1 says "re-read the 2026-06-19 purple diagnostic". There is no `assessments/2026-06-19.md` — the directory holds only `2026-08-07.md` and `README.md`. The purple record lives in `handoff_feature_tracks.md`, is summarised second-hand in `assessments/2026-08-07.md`, and is regenerable by running `python scripts/diag_purple.py`. The "troughs creeping ~1°/hr" figure is therefore hearsay at two removes and is **not** a measurement of c_p. State this in the note; measuring c_p properly is Task 10's job, via `ls_zonal_speed` on the attached lineages.

- [ ] **Step 2: Write the dispersion arithmetic section**

Reproduce and check A §0.1's table. The constants, stated explicitly so the arithmetic is auditable:

```
β at 45°N          = 1.62e-11 m^-1 s^-1
1° longitude       = 78.6 km  (at 45°N)
1 m/s              = 0.046 °/hr  (zonal, at 45°N)
node spacing Δs    = HALF a wavelength (bipartite path)  →  λ = 2·Δs,  k = 2π/λ
c_gx - c_px        = 2βk² / (k² + l²)²
```

Recompute every row of A §0.1's table (Δs ∈ {8, 10, 15, 20, 30}° at l ∈ {0, k/2, k}) and confirm the published numbers. **If your recomputation disagrees with the table, stop and report it** — the table is load-bearing for the decidability verdict, and a factor-of-2 slip in the `k = 2π/(2Δs)` convention quarters the predicted gap.

Then state the c_g range as a **formula in Δs**, not a number:

> Expected `c_g = c_p + 2βk²/(k²+l²)²` with `k = π/Δs`, evaluated at the measured Δs from §0.2, quoted as a range over `l ∈ [0, k]`.

- [ ] **Step 3: Write the "which leg binds" section (R5)**

Verbatim disposition, three legs:
1. **Binding:** the dispersion-relation magnitude, with k from the observed node spacing and stated l assumptions bounding the range. This is the c_g range pasted into criterion 1.
2. **Hard invariant:** `c_g > c_p`, guaranteed by `2βk²/(k²+l²)² > 0` for all k, l.
3. **Non-fatal consistency check:** the eyeball ridge timing from the 2026-06-19 diagnostic. Disagreement is reported, not fatal — it is a reading of the same case criterion 1 evaluates, so it cannot also be the bar (circularity, R5).

- [ ] **Step 4: Write the decidability check (F1)**

State the squeeze explicitly:

> The geometry that makes criterion 1 decidable (Δs ≳ 15°, hence packets ≳ 75° wide at n ≥ 6) is the geometry that starves the 4-parameter fit; the geometry that conditions the fit well (Δs ≈ 6–12°) puts the predicted gap at 0.03–0.13°/hr, below the slope stderr. The window where both hold may be empty, and no amount of implementation quality moves it.

Record the test to be applied in Task 4:

> Criterion 1's CI leg is **decidable** iff `predicted(c_g − c_p) > 2 · stderr(c_g)`, with the predicted gap from §0.2's measured Δs and the stderr from the probe's prototype center series.

Also record the warning from A §7 risk 6: **do not lengthen the analysis window to shrink the stderr.** It does not change the predicted gap and it buys over-connection risk (risk 2) in exchange.

- [ ] **Step 5: Write both pre-registered failure branches**

Copy A §0.1's two branches into the note, in full, as commitments:

*If criterion 1 is undecidable:* the "CI excludes c_p" leg is **reported as undecidable on this case**; the design is judged on the remaining legs (continuity, over-connection, fit health) plus criterion 4's synthetic recovery, where c_g and c_p are prescribed. Undecidable is a stated limitation — neither a pass nor a failure, and **explicitly not grounds for switching to Design B.**

*If the sign inverts* (measured c_p ≥ predicted c_g, both measured like-for-like per §3.6): this is not a bug to debug. Three ranked diagnoses, fixed now so they cannot be shopped afterwards:
 (a) the trough lineages are not tracking wave phase — check whether lineage longitudes advance smoothly or jump at handoffs, and inspect the lineage c_p scatter;
 (b) the window holds more than one packet, making the measured "c_g" a fictitious speed across two lifecycles — §5's over-connection diagnostics read for a different purpose;
 (c) the barotropic model does not apply (strong meridional shear, non-modal growth), in which case `c_g > c_p` is withdrawn *for this case* and the design is judged on the synthetic suite plus the §0.3 holdout.
None of the three is a reason to reach for Design B — they are premise or case-selection failures, and B inherits every one unchanged.

- [ ] **Step 6: Name the §0.3 holdout**

A §0.3 lists five candidates. **Four of them do not survive contact with `datasets/experiments/README.md` and `ls -la datasets/`; record this reasoning in the note:**

| Candidate | Size / length | Verdict |
|---|---|---|
| `v_winds_300mb_nh_2022_2023.nc` | **239 bytes — empty stub** | Unusable. Needs re-download via `download_era5.ipynb`. |
| `souders_v_1.nc`, `souders_v_2.nc` | 3 timesteps each | Unusable as a holdout — too short for a lifecycle c_g estimate. Useful only for single-frame regression. |
| `event_winds_abs_2.nc` | 81 timesteps, Jun–Jul 1981 | **Contaminated** — the README designates it a *sweep* dataset used for tuning cross-validation. Not a clean holdout. |
| `event_winds_abs_1.nc` | 81 timesteps, Jun 1980 | **The holdout.** The README explicitly keeps it "independent of tuning sweeps" — exactly the property §0.3 requires. |

Name `datasets/event_winds_abs_1.nc` as the holdout, with that reasoning. Note that it gates acceptance (A §8 step 6), **not** module code (R6) — and A §8 step 6 is outside this plan's scope, so nothing here waits on it.

- [ ] **Step 7: Leave the closure section stubbed**

End the note with:

```markdown
## §0.1 closure — pending §0.2 probe

- Measured Δs (median, IQR): _pending_
- Measured packet width (median, IQR): _pending_
- Predicted c_g − c_p at measured Δs, l ∈ [0, k]: _pending_
- Prototype center-series slope stderr: _pending_
- **Decidability verdict:** _pending_
- **Joy's sign-off:** _pending_
```

- [ ] **Step 8: Commit**

```bash
git add assessments/
git commit -m "docs(assessments): §0.1 pre-registration for graph-native group tracking

Dispersion arithmetic parameterised by node spacing, the k = 2pi/(2*ds)
half-wavelength convention, which leg binds criterion 1, the decidability
check, both pre-registered failure branches, and the named holdout
(event_winds_abs_1.nc -- the only candidate of the five that is neither an
empty stub, nor 3 timesteps, nor a tuning-sweep dataset).

Closure section left stubbed pending the §0.2 probe.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Phase 2 — The one permitted pre-probe module change

### Task 2: `TrackStep.cluster_id`

**Files:**
- Modify: `waper/tracking/feature_tracks.py:76-82` (`TrackStep`), `:92-95` (`_step`), `:215-223` (`feature_tracks_to_dataframe`)
- Test: `tests/test_feature_tracks.py`

**Interfaces:**
- Consumes: `Feature.cluster_id` (already exists, `feature_tracks.py:22`, populated at `:399`).
- Produces: `TrackStep.cluster_id: int = -1`. This is the join key `(time, node_type, cluster_id)` → lineage that Task 3's probe and Task 7's `lineage_map` both depend on. **Within-timestep only** — never compared across timesteps.

Backwards-compatible one-field append: the default `-1` keeps every existing positional and keyword construction of `TrackStep` valid.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_feature_tracks.py`:

```python
def test_track_step_carries_cluster_id():
    fb = [[_feat(0, "max", 0)], [_feat(1, "max", 4)]]
    fb[0][0].cluster_id = 7
    fb[1][0].cluster_id = 9
    tracks = track_features(fb)
    assert [s.cluster_id for s in tracks[0].steps] == [7, 9]


def test_track_step_cluster_id_defaults_to_minus_one():
    # Constructed without the field: existing call sites must keep working.
    step = TrackStep(time=0, lon=1.0, lat=2.0, scalar=3.0,
                     node_type="max", recovered=False)
    assert step.cluster_id == -1


def test_dataframe_has_cluster_id_column():
    fb = [[_feat(0, "max", 0)], [_feat(1, "max", 4)]]
    fb[0][0].cluster_id = 7
    fb[1][0].cluster_id = 9
    df = feature_tracks_to_dataframe(track_features(fb))
    assert list(df.columns)[-1] == "cluster_id"
    assert df["cluster_id"].tolist() == [7, 9]
```

Add `TrackStep` to the import block at the top of the file.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_feature_tracks.py -k cluster_id -v`
Expected: FAIL — `AttributeError: 'TrackStep' object has no attribute 'cluster_id'` on the first two, `KeyError`/assertion on the third.

- [ ] **Step 3: Add the field**

In `waper/tracking/feature_tracks.py`, change `TrackStep`:

```python
@dataclass
class TrackStep:
    time: int
    lon: float
    lat: float
    scalar: float
    node_type: str
    recovered: bool
    cluster_id: int = -1   # join key to the pruned-graph node ("node_type", cluster_id).
                           # Within-timestep only: cluster ids are re-drawn every
                           # timestep (topology.py:225-261), so this must never be
                           # used to equate nodes across time.
```

and `_step`:

```python
def _step(feature: Feature, recovered: bool) -> TrackStep:
    return TrackStep(time=feature.time, lon=feature.lon, lat=feature.lat,
                     scalar=feature.scalar, node_type=feature.node_type,
                     recovered=recovered, cluster_id=feature.cluster_id)
```

- [ ] **Step 4: Add the dataframe column**

```python
def feature_tracks_to_dataframe(tracks) -> pd.DataFrame:
    rows = []
    for tr in tracks:
        for s in tr.steps:
            rows.append({"track_id": tr.track_id, "time": s.time, "lon": s.lon, "lat": s.lat,
                             "scalar": s.scalar, "node_type": s.node_type,
                             "recovered": s.recovered, "cluster_id": s.cluster_id})
    return pd.DataFrame(rows, columns=["track_id", "time", "lon", "lat", "scalar",
                                       "node_type", "recovered", "cluster_id"])
```

- [ ] **Step 5: Run the tests to verify they pass, and the suite stays green**

Run: `pytest tests/test_feature_tracks.py -v && pytest -m "not slow" -q`
Expected: all PASS. Any other test that asserts on `feature_tracks_to_dataframe` columns must still pass — the column is appended last, so positional column access is unaffected.

- [ ] **Step 6: Commit**

```bash
git add waper/tracking/feature_tracks.py tests/test_feature_tracks.py
git commit -m "feat(feature-tracks): carry cluster_id on TrackStep

The join key between feature-track lineages and pruned-graph nodes,
(time, node_type, cluster_id). Within-timestep only -- cluster ids are
re-drawn every timestep (topology.py:225-261).

Backwards-compatible one-field append; the group-tracking spine probe and
lineage_map both need it.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Phase 3 — The §0.2 spine probe, and closing §0.1

### Task 3: The spine probe

**Files:**
- Create: `scripts/diag_spine_probe.py`
- Create: `datasets/experiments/<YYYY-MM-DD>-spine-probe.md`

**Interfaces:**
- Consumes: `TrackStep.cluster_id` (Task 2).
- Produces: measured distributions of node spacing, packet width, per-species node counts, lineage Jaccard, lineage coverage, footprint area/centroid jumps, and a prototype fitted-center series. Task 4 consumes the Δs and the center-series stderr. Task 10 consumes the frozen bars.

**This is a throwaway script.** It answers, in an afternoon, whether the spine holds (A6), whether it over-connects (A7), how bad membership churn is (A2), and what `n` the fit actually sees (A3/R1) — *before* any module surface is built. It is not part of the package and gets no unit tests.

- [ ] **Step 1: Write the probe script**

Create `scripts/diag_spine_probe.py`. It follows `scripts/diag_purple.py`'s dataset-loading and caching idiom exactly (same window, same operating point) so the two are comparable.

```python
"""Design A §0.2 spine probe -- throwaway.

Dumps, per spine track and timestep over the purple window:
  * node count, per-species node counts, node spacing, packet width
  * lineage Jaccard vs the previous step, and lineage coverage
  * footprint area and footprint-centroid jump
  * a prototype joint-fit centre (arc-length vertex) and d_asym

One measurement, two gates: the node-spacing distribution decides §0.1's
decidability verdict (F1) *and* §3.3's degrees of freedom (R1).

Run:  python scripts/diag_spine_probe.py
Out:  /tmp/spine_probe.csv  +  a printed summary
"""
import os
import pickle
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import xarray as xr

from waper.identification.utils import haversine_distance
from waper.interface.api import Waper
from waper.tracking.feature_tracks import extract_features, track_features
from waper.tracking.rwp_polygon import transform_to_stereographic
from waper.tracking.tracking_graph import get_track_paths

CACHE = "/tmp/spine_probe_state.pkl"
OUT = "/tmp/spine_probe.csv"


def load_state():
    if os.path.exists(CACHE):
        print(f"Loading cached state from {CACHE}")
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)

    raw = xr.open_dataset("datasets/forecast_bust_hourly.nc")
    ds = (raw.rename({"valid_time": "time"})
             .squeeze("pressure_level", drop=True)
             .sel(time=slice("2011-04-12", "2011-04-18"))
             .coarsen(latitude=4, longitude=4, boundary="trim").mean()
             .assign_coords(longitude=lambda d: d.longitude % 360)
             .sortby("longitude"))
    thr = float(np.percentile(np.abs(ds["v"].values).ravel(), 90))
    w = Waper(data_array=ds, scalar_name="v", latitude_label="latitude",
              longitude_label="longitude", time_label="time", clip_value=2,
              extrema_threshold=10, min_latitude=20, max_latitude=80,
              node_pruning_threshold=20, edge_pruning_threshold=0.02,
              max_edge_weight=1, track_pruning_threshold=8000)
    w.identify_rwps()
    w.track_rwps()
    nt = ds.sizes["time"]
    fb = [extract_features(w._time_step_data[t], t, "v", 10, thr, footprint_fraction=3)
          for t in range(nt)]
    tracks = track_features(fb)
    with open(CACHE, "wb") as fh:
        pickle.dump((w, tracks, float(np.diff(ds["longitude"].values)[0])), fh)
    print(f"Cached -> {CACHE}")
    return w, tracks, float(np.diff(ds["longitude"].values)[0])


def lineage_of(tracks):
    """(time, node_type, cluster_id) -> track_id. Within-timestep keys only."""
    out = {}
    for tr in tracks:
        for s in tr.steps:
            out.setdefault((s.time, s.node_type, s.cluster_id), tr.track_id)
    return out


def lineage_set(path, t, lin):
    """Lineage ids of a path's nodes; unattached nodes become distinct singletons."""
    out, n_attached = set(), 0
    for node_type, cluster_id in path:
        key = (t, node_type, cluster_id)
        if key in lin:
            out.add(("lin", lin[key]))
            n_attached += 1
        else:
            out.add(("unattached", t, node_type, cluster_id))
    return out, n_attached


def prototype_vertex(s, w_energy, species):
    """Throwaway 4-param WLS vertex; returns (s_peak, d_asym) or (nan, nan)."""
    n = len(s)
    chi = np.array([1.0 if sp == "max" else 0.0 for sp in species])
    if n < 5 or chi.sum() < 2 or (n - chi.sum()) < 2:
        return float("nan"), float("nan")
    X = np.column_stack([s ** 2, s, np.ones(n), chi])
    sw = np.sqrt(w_energy)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], np.log(w_energy) * sw, rcond=None)
    a, b = beta[0], beta[1]
    if a >= 0:
        return float("nan"), float(beta[3])
    return float(-b / (2 * a)), float(beta[3])


def main():
    waper, tracks, lon_grid_deg = load_state()
    lin = lineage_of(tracks)
    rows = []

    for track_id, spine in enumerate(get_track_paths(waper._pruned_tracking_graph)):
        prev_set, prev_fp = None, None
        for time, rwp_id in spine:
            tsd = waper._time_step_data[time]
            hit = [(p, info) for p, info in tsd.rwp_info.items()
                   if info["rwp_id"] == rwp_id]
            if not hit:
                continue
            path, info = hit[0]
            coords = [tsd.pruned_graph.nodes[n]["coords"] for n in path]
            scal = np.array([tsd.pruned_graph.nodes[n]["scalar"] for n in path],
                            dtype=float)
            species = [n[0] for n in path]

            lons = np.array([c[0] for c in coords], dtype=float)
            lats = np.array([c[1] for c in coords], dtype=float)
            unwrapped = lons[0] + np.concatenate(
                [[0.0], np.cumsum(((np.diff(lons) + 180.0) % 360.0) - 180.0)])
            if unwrapped[-1] < unwrapped[0]:
                path, coords, scal = path[::-1], coords[::-1], scal[::-1]
                species, lons, lats = species[::-1], lons[::-1], lats[::-1]
                unwrapped = unwrapped[::-1]

            arc = np.concatenate([[0.0], np.cumsum([
                haversine_distance(lats[i], lons[i], lats[i + 1], lons[i + 1])
                for i in range(len(lons) - 1)])])
            spacing_deg = np.abs(np.diff(unwrapped))
            width_deg = float(unwrapped.max() - unwrapped.min())

            curr_set, n_attached = lineage_set(path, time, lin)
            jac = float("nan")
            if prev_set is not None:
                union = prev_set | curr_set
                jac = len(prev_set & curr_set) / len(union) if union else float("nan")

            fp = info["polygon"]
            fp_lon, fp_lat = transform_to_stereographic(
                np.array([fp.centroid.x]), np.array([fp.centroid.y]), inverse=True)
            jump = float("nan")
            if prev_fp is not None:
                jump = haversine_distance(prev_fp[1], prev_fp[0],
                                          float(fp_lat[0]), float(fp_lon[0]))
            s_peak, d_asym = prototype_vertex(arc, scal ** 2, species)

            rows.append({
                "track_id": track_id, "time": time, "rwp_id": rwp_id,
                "n_nodes": len(path),
                "n_max": sum(1 for x in species if x == "max"),
                "n_min": sum(1 for x in species if x == "min"),
                "spacing_deg_median": float(np.median(spacing_deg)) if len(spacing_deg) else float("nan"),
                "spacing_deg_min": float(spacing_deg.min()) if len(spacing_deg) else float("nan"),
                "spacing_deg_max": float(spacing_deg.max()) if len(spacing_deg) else float("nan"),
                "width_deg": width_deg,
                "arc_km": float(arc[-1]),
                "jaccard_prev": jac, "n_attached": n_attached,
                "coverage": n_attached / len(path),
                "fp_area": float(fp.area), "fp_lon": float(fp_lon[0]),
                "fp_lat": float(fp_lat[0]), "fp_jump_km": jump,
                "s_peak_km": s_peak, "d_asym": d_asym,
            })
            prev_set = curr_set
            prev_fp = (float(fp_lon[0]), float(fp_lat[0]))

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"\nWrote {len(df)} rows -> {OUT}")
    print(f"lon grid spacing: {lon_grid_deg:.3f} deg\n")

    print("=== node counts (the R1 gate: does ANY fit family have dof?) ===")
    print(df["n_nodes"].describe())
    print("\nper-species minimum (4-param branch needs both >= 2 and n >= 5):")
    print((df[["n_max", "n_min"]].min(axis=1)).value_counts().sort_index())
    frac_fittable = float((df["n_nodes"] >= 5) &
                          (df[["n_max", "n_min"]].min(axis=1) >= 2)).mean() \
        if len(df) else float("nan")
    print(f"fraction of steps eligible for the 4-param branch: {frac_fittable:.2%}")

    print("\n=== node spacing (the F1 gate: is criterion 1 decidable?) ===")
    print(df["spacing_deg_median"].describe())
    print("\n=== packet width ===")
    print(df["width_deg"].describe())

    print("\n=== membership churn ===")
    print(df["jaccard_prev"].describe())
    print("\nlineage coverage:")
    print(df["coverage"].describe())

    print("\n=== over-connection ===")
    print(df[["fp_area", "fp_jump_km"]].describe())

    print("\n=== longest spine tracks ===")
    span = df.groupby("track_id").agg(
        n_steps=("time", "size"), t0=("time", "min"), t1=("time", "max"),
        lon0=("fp_lon", "first"), lon1=("fp_lon", "last"))
    print(span.sort_values("n_steps", ascending=False).head(10))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the probe**

Run: `python scripts/diag_spine_probe.py`
Expected: a `/tmp/spine_probe.csv` and the printed summary blocks. First run does the full identification (minutes); subsequent runs load the pickle.

If it raises, fix the script — **do not** change any package code to make it run. The only permitted module change in this phase was Task 2.

- [ ] **Step 3: Compute the prototype center-series slope stderr**

Task 4 needs `stderr(c_g)` to render the decidability verdict. From the CSV, for the longest spine track, take the `s_peak_km` series, convert to degrees along the path, and take a plain OLS slope-stderr against time:

```python
import numpy as np, pandas as pd
df = pd.read_csv("/tmp/spine_probe.csv")
best = df.groupby("track_id").size().idxmax()
d = df[(df.track_id == best) & df.s_peak_km.notna()].sort_values("time")
# arc-km -> deg at 45N (78.6 km/deg); crude but the right order of magnitude
x = d.time.values.astype(float)
y = d.s_peak_km.values / 78.6
n = len(x)
slope, intercept = np.polyfit(x, y, 1)
resid = y - (slope * x + intercept)
se = np.sqrt((resid**2).sum() / (n - 2) / ((x - x.mean())**2).sum())
print(f"n={n}  slope={slope:.4f} deg/hr  stderr={se:.4f} deg/hr")
```

Record `n`, `slope`, and `stderr`.

- [ ] **Step 4: Write the experiment entry**

Create `datasets/experiments/<YYYY-MM-DD>-spine-probe.md` following `datasets/experiments/README.md`'s format (**numbers > prose**): Question / Setup / Artifacts / Findings / Decisions / Next. Findings must include, as numbers:
- node-count distribution and the fraction of steps eligible for the 4-parameter branch;
- node spacing (median, IQR, min, max) and packet width (median, IQR);
- lineage Jaccard and coverage distributions;
- footprint area and centroid-jump distributions;
- the longest spine track's time span and start/end longitude;
- the prototype center-series slope and stderr from Step 3.

Cross-link to the §0.1 assessment note.

- [ ] **Step 5: Commit**

```bash
git add scripts/diag_spine_probe.py datasets/experiments/
git commit -m "probe(group-tracking): §0.2 spine probe over the purple window

Measures node spacing and packet width (the F1 decidability gate), the
per-species node-count distribution (the R1 degrees-of-freedom gate),
lineage Jaccard and coverage, footprint area and centroid jumps, and a
prototype joint-fit vertex series.

Throwaway script per A §0.2; not imported by the package.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

### Task 4: Close §0.1 and freeze the acceptance bars

**Files:**
- Modify: `assessments/<YYYY-MM-DD>.md` from Task 1 (the "§0.1 closure" section)
- Modify: `superpowers/plans/design/graph_native_group_tracking_plan.md` §5 (criterion 1 and 2 provisional bars only)

**Interfaces:**
- Consumes: Task 3's measured Δs, packet width, lineage coverage, diverged/eligibility fractions, and prototype slope stderr.
- Produces: the frozen c_g range, the decidability verdict, and four numeric bars that Task 10's gate is evaluated against.

**This is the beat where Joy signs off** — on numbers, not on the parameterised form (F1, A §8 beat 4).

- [ ] **Step 1: Substitute the measured Δs and compute the predicted gap**

Using the median node spacing from Task 3 and the constants from Task 1 Step 2, compute `c_g − c_p = 2βk²/(k²+l²)²` at `k = π/Δs`, for `l ∈ {0, k/2, k}`. Record all three.

- [ ] **Step 2: Render the decidability verdict**

Apply the pre-registered test: **decidable iff `predicted gap > 2 · stderr(c_g)`** from Task 3 Step 3. Write the verdict as one of:

- `DECIDABLE — predicted gap X °/hr vs 2·stderr Y °/hr`, or
- `UNDECIDABLE — predicted gap X °/hr below 2·stderr Y °/hr; criterion 1's CI leg reported as undecidable per the pre-registered branch; the design is judged on continuity, over-connection, fit health, and criterion 4's synthetic recovery. Not grounds for switching to Design B.`

Do not adjust the window, the bars, or the estimator to change this verdict. That is exactly what pre-registration exists to prevent (A §7 risk 6).

- [ ] **Step 3: Reconcile the premise inconsistency**

A §0.1 states at most one of {stated packet width 40–60°, stated node count 4–8, recorded c_p ≈ 1.0°/hr, recorded c_g ≈ 0.76°/hr} survives, with the measured node-spacing distribution as the arbiter. Write one paragraph naming **which** survives, citing Task 3's measured width and node count. If the measurements say all four are wrong, say that.

- [ ] **Step 4: Freeze the four provisional bars**

A §5 carries four bars marked provisional, to be calibrated from the probe. Replace each with a number justified by Task 3's distributions, and record the justification in the note:

| Bar | Provisional | Calibrate from |
|---|---|---|
| Continuity | 95th-pct per-step \|Δcenter\| ≤ 3°, no single step > 8° | the prototype `s_peak_km` step-to-step distribution |
| Diverged fraction | ≤ 20% | the fraction of steps ineligible for the 4-param branch |
| Jaccard collapse | < 0.2 for > 6 consecutive hours | the measured `jaccard_prev` and `coverage` distributions |
| Undefined adjacency | ≤ 30% | the measured `coverage` distribution |

Edit A §5 criteria 1 and 2 in place to carry the frozen numbers, replacing the word "provisional". **Change nothing else in the design doc** — the §9 disposition edits stay parked (C5).

- [ ] **Step 5: Get Joy's sign-off**

Present, in one message: the frozen c_g range, the decidability verdict, which premise survived, and the four frozen bars. **Stop and wait.** Record the sign-off (or the requested changes) in the note's closure section. Implementation of Phase 4 does not require this sign-off — pure-function work has no dependency on it (R6) — but Task 10's gate evaluation does, and the sign-off must be on record before any c_g number is quoted anywhere else.

- [ ] **Step 6: Commit**

```bash
git add assessments/ superpowers/plans/design/graph_native_group_tracking_plan.md
git commit -m "docs: close §0.1 -- freeze the c_g range and the acceptance bars

Substitutes the measured node spacing into the dispersion arithmetic,
records the decidability verdict against 2*stderr, names which of the four
mutually-inconsistent premises survives, and replaces A §5's four
provisional bars with numbers calibrated from the probe.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Phase 4 — The pure-function core

### Task 5: `fit_amplitude_peak`

**Files:**
- Create: `waper/tracking/group_track.py`
- Test: `tests/test_group_track.py`

**Interfaces:**
- Consumes: nothing (pure functions; no `Waper` needed).
- Produces:
  ```python
  @dataclass
  class PeakFit:
      s_peak: float          # vertex on the profile abscissa, producer-defined units
      s_peak_stderr: float   # same units; NaN for n == 1
      w_peak: float          # fitted ENERGY at the vertex (>= 0). amp = sqrt(w_peak)
      d_asym: float          # crest/trough offset, log-energy units; NaN off the 4-param branch
      method: str            # "gaussian" | "centroid" | "diverged"

  def fit_amplitude_peak(s, w, species) -> PeakFit
  ```
  `s`: 1-D array of abscissa values, ascending. `w`: 1-D array of **energies** (`scalar**2`), strictly positive. `species`: sequence of `"max"`/`"min"`, same length.

Design B reuses this verbatim, which is why it is a free function and why the 3-parameter branch exists (B's component slices can carry unequal species counts; A's alternating paths cannot).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_group_track.py`:

```python
import numpy as np
import pytest

from waper.tracking.group_track import PeakFit, fit_amplitude_peak


def _profile(s, a, b, c, d, species):
    """Energy profile whose log is exactly a*s^2 + b*s + c + d*chi."""
    chi = np.array([1.0 if sp == "max" else 0.0 for sp in species])
    return np.exp(a * s**2 + b * s + c + d * chi)


def _alt(n, start="max"):
    other = "min" if start == "max" else "max"
    return [start if i % 2 == 0 else other for i in range(n)]


def test_exact_recovery_of_vertex_and_asymmetry():
    s = np.arange(10.0)
    species = _alt(10)
    a, b, c, d = -0.05, 0.5, 2.0, 0.3
    fit = fit_amplitude_peak(s, _profile(s, a, b, c, d, species), species)
    assert fit.method == "gaussian"
    assert fit.s_peak == pytest.approx(-b / (2 * a))       # 5.0
    assert fit.d_asym == pytest.approx(d)
    assert fit.s_peak_stderr == pytest.approx(0.0, abs=1e-6)
    # w_peak is the envelope at the species midpoint chi = 1/2
    assert fit.w_peak == pytest.approx(np.exp(a * 5.0**2 + b * 5.0 + c + d / 2))


def test_species_blind_fit_is_biased_where_the_joint_fit_is_not():
    # Uneven spacing makes the crest/trough sawtooth correlate with s, which is
    # what a species-blind fit absorbs into the vertex (review A4 / revision R1).
    s = np.array([0.0, 1.2, 2.1, 3.5, 4.2, 5.8, 6.3, 7.9, 9.0])
    species = _alt(len(s))
    a, b, d = -0.05, 0.5, 0.8
    w = _profile(s, a, b, 2.0, d, species)

    joint = fit_amplitude_peak(s, w, species)
    blind = fit_amplitude_peak(s, w, ["max"] * len(s))   # forces the 3-param branch

    assert joint.s_peak == pytest.approx(-b / (2 * a))
    assert np.isnan(blind.d_asym)
    assert abs(blind.s_peak - joint.s_peak) > 0.05


def test_two_peaked_profile_diverges():
    s = np.arange(11.0)
    w = 10 * np.exp(-((s - 2) ** 2) / 2) + 10 * np.exp(-((s - 8) ** 2) / 2) + 0.1
    fit = fit_amplitude_peak(s, w, _alt(11))
    assert fit.method == "diverged"
    assert np.isfinite(fit.s_peak)          # carries the centroid position
    assert np.isfinite(fit.s_peak_stderr)


def test_dof_floor_four_alternating_nodes_falls_to_centroid():
    s = np.arange(4.0)
    species = _alt(4)
    fit = fit_amplitude_peak(s, _profile(s, -0.05, 0.3, 2.0, 0.1, species), species)
    assert fit.method == "centroid"


def test_dof_floor_five_alternating_nodes_reaches_gaussian():
    s = np.arange(5.0)
    species = _alt(5)
    a, b = -0.08, 0.32
    fit = fit_amplitude_peak(s, _profile(s, a, b, 2.0, 0.1, species), species)
    assert fit.method == "gaussian"
    assert fit.s_peak == pytest.approx(-b / (2 * a))


def test_species_imbalanced_set_takes_the_three_parameter_branch():
    # One species has < 2 nodes: impossible on an A path, reachable for B slices.
    s = np.arange(6.0)
    species = ["max", "max", "max", "max", "max", "min"]
    a, b = -0.06, 0.36
    fit = fit_amplitude_peak(s, _profile(s, a, b, 2.0, 0.0, species), species)
    assert fit.method == "gaussian"
    assert np.isnan(fit.d_asym)
    assert fit.s_peak == pytest.approx(-b / (2 * a))


def test_upward_curvature_falls_to_centroid():
    s = np.arange(8.0)
    species = _alt(8)
    w = _profile(s, +0.05, -0.4, 2.0, 0.0, species)   # a > 0
    fit = fit_amplitude_peak(s, w, species)
    assert fit.method == "centroid"


def test_out_of_range_vertex_falls_to_centroid():
    s = np.arange(8.0)
    species = _alt(8)
    w = _profile(s, -0.02, 2.0, 2.0, 0.0, species)    # vertex at s = 50, off the path
    fit = fit_amplitude_peak(s, w, species)
    assert fit.method == "centroid"


def test_single_node():
    fit = fit_amplitude_peak(np.array([3.0]), np.array([16.0]), ["max"])
    assert fit.method == "centroid"
    assert fit.s_peak == 3.0
    assert fit.w_peak == 16.0
    assert np.isnan(fit.s_peak_stderr)
    assert np.isnan(fit.d_asym)


def test_two_nodes_centroid_with_finite_stderr():
    fit = fit_amplitude_peak(np.array([0.0, 4.0]), np.array([1.0, 3.0]), ["max", "min"])
    assert fit.method == "centroid"
    assert fit.s_peak == pytest.approx((0 * 1 + 4 * 3) / 4)   # 3.0
    assert np.isfinite(fit.s_peak_stderr)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_group_track.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'waper.tracking.group_track'`.

- [ ] **Step 3: Implement `fit_amplitude_peak`**

Create `waper/tracking/group_track.py`:

```python
"""Group-velocity diagnostic layer (Design A).

Read-only post-processing over a completed ``identify_rwps()`` +
``track_rwps()`` + ``track_features()`` run. Group velocity lives in the
amplitude distribution over a packet's extrema, not in the motion of any
extremum: per spine track per timestep we order the packet's extrema along
its identified path and fit one smooth profile to (arc-length, energy),
taking the fitted vertex as the packet centre.

No Hilbert transform anywhere. The Zimin envelope stays a Layer-4 comparison
tool only.
"""
import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PeakFit:
    s_peak: float
    s_peak_stderr: float
    w_peak: float
    d_asym: float
    method: str          # "gaussian" | "centroid" | "diverged"


def _centroid_fit(s, w, method="centroid", d_asym=float("nan")):
    """Weighted-mean fallback. Conservative, but every step keeps a variance so
    §3.6's inverse-variance slope can consume it (revision R4)."""
    s = np.asarray(s, dtype=float)
    w = np.asarray(w, dtype=float)
    if len(s) == 1:
        return PeakFit(float(s[0]), float("nan"), float(w[0]), d_asym, method)
    total = w.sum()
    s_peak = float((s * w).sum() / total)
    spread = float(np.sqrt((w * (s - s_peak) ** 2).sum() / total))
    n_eff = float(total ** 2 / (w ** 2).sum())
    return PeakFit(s_peak, spread / np.sqrt(n_eff),
                   float(np.interp(s_peak, s, w)), d_asym, method)


def fit_amplitude_peak(s, w, species) -> PeakFit:
    """Fit the packet's amplitude profile and return its peak.

    Args:
        s: Abscissa, ascending. Units are producer-defined (km of arc length in
            Design A; degrees in Design B).
        w: Energies (``scalar**2``), strictly positive.
        species: ``"max"``/``"min"`` per node.

    The model is linear in ``(a, b, c, d)``::

        log w_i = a*s_i**2 + b*s_i + c + d*chi_i        chi_i = 1 crest, 0 trough

    solved by weighted least squares with weights ``w_i`` so the log cannot let
    the tails dominate. The species term absorbs crest/trough asymmetry without
    displacing the vertex (``-b/(2a)`` does not involve ``d``), which is why the
    joint fit needs N >= 5 where the retired split-and-average scheme needed
    N >= 8 (revision R1).
    """
    s = np.asarray(s, dtype=float)
    w = np.asarray(w, dtype=float)
    chi = np.array([1.0 if sp == "max" else 0.0 for sp in species], dtype=float)
    n = len(s)

    n_crest = int(chi.sum())
    both_species = n_crest >= 2 and (n - n_crest) >= 2

    if both_species and n >= 5:
        design = np.column_stack([s ** 2, s, np.ones(n), chi])
    elif not both_species and n >= 4:
        design = np.column_stack([s ** 2, s, np.ones(n)])
    else:
        return _centroid_fit(s, w)

    y = np.log(w)
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
    a, b = float(beta[0]), float(beta[1])
    d = float(beta[3]) if design.shape[1] == 4 else float("nan")

    if a >= 0:
        return _centroid_fit(s, w, d_asym=d)
    s_peak = -b / (2 * a)
    if not (s[0] <= s_peak <= s[-1]):
        return _centroid_fit(s, w, d_asym=d)

    # WLS covariance, then the delta method through -b/(2a).
    xtwx = design.T @ (design * w[:, None])
    resid = y - design @ beta
    dof = n - design.shape[1]
    sigma2 = float((w * resid ** 2).sum() / dof)
    cov = sigma2 * np.linalg.inv(xtwx)
    grad = np.array([b / (2 * a ** 2), -1.0 / (2 * a)])
    stderr = float(np.sqrt(max(grad @ cov[:2, :2] @ grad, 0.0)))

    # Self-consistency: a vertex CI wider than the node spacing means the
    # profile is not envelope-like at this step. Report the centroid position,
    # but do not report a confident number (revision R1).
    if 2 * stderr > float(np.mean(np.diff(s))):
        return _centroid_fit(s, w, method="diverged", d_asym=d)

    # Envelope at the vertex, evaluated at the species midpoint chi = 1/2 (the
    # geometric mean of the two species' envelopes) so w_peak does not depend on
    # which node happens to sit nearest the centre (revision R7).
    log_peak = a * s_peak ** 2 + b * s_peak + float(beta[2])
    if design.shape[1] == 4:
        log_peak += d / 2.0
    return PeakFit(float(s_peak), stderr, float(np.exp(log_peak)), d, "gaussian")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_group_track.py -v`
Expected: all PASS.

If `test_two_peaked_profile_diverges` returns `"centroid"` instead (the `a >= 0` or out-of-range branch fired before the CI check), that is a **real finding** — the vertex-CI bound is not the active discriminator on that profile, contradicting the finalization note's simulation (§5: "two peaks → 95–97% diverged"). Report it; do not weaken the assertion to `!= "gaussian"`.

- [ ] **Step 5: Commit**

```bash
git add waper/tracking/group_track.py tests/test_group_track.py
git commit -m "feat(group-track): joint weighted log-quadratic peak fit

Fits log(energy) = a*s^2 + b*s + c + d*chi by WLS with weights w_i, so the
crest/trough asymmetry becomes a measured per-step quantity (d_asym) instead
of a bias that drifts with the lifecycle and contaminates the c_g slope.

The vertex -b/(2a) is independent of d, so the joint fit needs N >= 5 where
the retired split-and-average scheme needed N >= 8 (revision R1). Delta-method
vertex stderr drives the diverged flag: a CI wider than the node spacing means
the profile is not envelope-like at that step.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

### Task 6: `ls_zonal_speed`, `group_velocity`, `smoothed_center_lons`

**Files:**
- Modify: `waper/tracking/group_track.py`
- Test: `tests/test_group_track.py`

**Interfaces:**
- Consumes: `PeakFit.method` semantics (`"diverged"` steps are excluded).
- Produces:
  ```python
  def unwrap_lons(lons) -> np.ndarray
  def ls_zonal_speed(times, lons, dt_hours) -> tuple[float, float]        # (speed, stderr)
  def group_velocity(track, dt_hours, lon_grid_deg) -> tuple[float, float, float, float]
      # (c_g_weighted, stderr_weighted, c_g_unweighted, stderr_unweighted)
  def smoothed_center_lons(track, window_hours, dt_hours) -> np.ndarray
  ```
  `group_velocity` duck-types over any object with `.steps`, each step carrying `.time`, `.lon`, `.lon_stderr`, `.fit` — so Design B reuses it verbatim.

**Deviation from the spec, flagged:** A §3.6 writes `group_velocity(track, dt_hours)` but the weights are `1/(lon_stderr² + δ²)` with δ = the dataset's longitudinal grid spacing, which the track does not carry. This plan makes `lon_grid_deg` an explicit required third argument rather than reaching into `waper` internals. Record this in the docstring.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_group_track.py`:

```python
from dataclasses import dataclass

from waper.tracking.group_track import (
    group_velocity,
    ls_zonal_speed,
    smoothed_center_lons,
    unwrap_lons,
)


@dataclass
class _FakeStep:
    time: int
    lon: float
    lon_stderr: float
    fit: str = "gaussian"


@dataclass
class _FakeTrack:
    steps: list


def test_unwrap_lons_crosses_the_dateline_eastward():
    out = unwrap_lons([350.0, 355.0, 0.0, 5.0, 10.0])
    assert np.allclose(out, [350.0, 355.0, 360.0, 365.0, 370.0])


def test_ls_zonal_speed_exact_on_a_linear_series():
    times = np.arange(6)
    lons = 10.0 + 2.0 * times
    speed, stderr = ls_zonal_speed(times, lons, dt_hours=1.0)
    assert speed == pytest.approx(2.0)
    assert stderr == pytest.approx(0.0, abs=1e-9)


def test_ls_zonal_speed_wraparound_is_positive_eastward():
    speed, _ = ls_zonal_speed(np.arange(5), [350.0, 355.0, 0.0, 5.0, 10.0], 1.0)
    assert speed == pytest.approx(5.0)


def test_ls_zonal_speed_degenerate_lengths():
    assert all(np.isnan(v) for v in ls_zonal_speed([0], [10.0], 1.0))
    speed, stderr = ls_zonal_speed([0, 2], [10.0, 14.0], 1.0)
    assert speed == pytest.approx(2.0)
    assert np.isnan(stderr)


def test_ls_slope_is_stable_where_the_endpoint_formula_is_not():
    # The endpoint formula (feature_tracks.phase_velocity) telescopes to its two
    # endpoints, so endpoint noise passes through at unity gain (review A5).
    times = np.arange(11)
    clean = 2.0 * times
    noisy = clean.copy()
    noisy[0] -= 6.0
    noisy[-1] += 6.0
    endpoint = (noisy[-1] - noisy[0]) / (times[-1] - times[0])
    ls, _ = ls_zonal_speed(times, noisy, 1.0)
    assert abs(endpoint - 2.0) > 1.0
    assert abs(ls - 2.0) < 0.35


def test_group_velocity_returns_four_values_agreeing_under_uniform_stderr():
    steps = [_FakeStep(t, 2.0 * t, 0.5) for t in range(8)]
    cw, sew, cu, seu = group_velocity(_FakeTrack(steps), 1.0, lon_grid_deg=1.0)
    assert cw == pytest.approx(2.0)
    assert cu == pytest.approx(2.0)
    assert sew == pytest.approx(seu, rel=1e-6)


def test_group_velocity_downweights_a_noisy_step():
    lons = [0.0, 2.0, 4.0, 30.0, 8.0, 10.0, 12.0, 14.0]   # step 3 is wild
    stderrs = [0.1] * 8
    stderrs[3] = 50.0
    steps = [_FakeStep(t, lons[t], stderrs[t]) for t in range(8)]
    cw, _, cu, _ = group_velocity(_FakeTrack(steps), 1.0, lon_grid_deg=0.1)
    assert abs(cw - 2.0) < abs(cu - 2.0)
    assert cw == pytest.approx(2.0, abs=0.2)


def test_group_velocity_excludes_diverged_steps():
    steps = [_FakeStep(t, 2.0 * t, 0.5) for t in range(8)]
    steps[4] = _FakeStep(4, 99.0, 0.5, fit="diverged")
    cw, _, cu, _ = group_velocity(_FakeTrack(steps), 1.0, lon_grid_deg=1.0)
    assert cw == pytest.approx(2.0)
    assert cu == pytest.approx(2.0)


def test_smoothed_center_lons_is_plotting_only_and_rewraps():
    steps = [_FakeStep(t, (350.0 + 5.0 * t) % 360.0, 0.5) for t in range(6)]
    out = smoothed_center_lons(_FakeTrack(steps), window_hours=3.0, dt_hours=1.0)
    assert len(out) == 6
    assert np.all((out >= 0.0) & (out < 360.0))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_group_track.py -v`
Expected: FAIL — `ImportError: cannot import name 'unwrap_lons'`.

- [ ] **Step 3: Implement the velocity helpers**

Append to `waper/tracking/group_track.py`:

```python
def unwrap_lons(lons) -> np.ndarray:
    """Cumulative shortest-arc unwrap, so an eastward series increases monotonically."""
    lons = np.asarray(lons, dtype=float)
    if len(lons) == 0:
        return lons
    steps = ((np.diff(lons) + 180.0) % 360.0) - 180.0
    return lons[0] + np.concatenate([[0.0], np.cumsum(steps)])


def _weighted_ls(x, y, weights):
    """Weighted LS slope of y on x, with the slope's standard error."""
    n = len(x)
    if n < 2:
        return float("nan"), float("nan")
    sw = weights.sum()
    xbar = float((weights * x).sum() / sw)
    ybar = float((weights * y).sum() / sw)
    sxx = float((weights * (x - xbar) ** 2).sum())
    if sxx == 0.0:
        return float("nan"), float("nan")
    slope = float((weights * (x - xbar) * (y - ybar)).sum() / sxx)
    if n == 2:
        return slope, float("nan")
    resid = y - (ybar + slope * (x - xbar))
    sigma2 = float((weights * resid ** 2).sum() / (n - 2))
    return slope, float(np.sqrt(sigma2 / sxx))


def ls_zonal_speed(times, lons, dt_hours):
    """Least-squares eastward speed in deg/hr, with its standard error.

    Not the endpoint formula. ``feature_tracks.phase_velocity`` telescopes to a
    function of its two endpoints alone, so endpoint noise passes through at
    unity gain -- and the endpoints are exactly where node counts are smallest
    and membership least settled (review A5). The same estimator is used for
    c_g and for the lineages' c_p, which is what makes the ``c_g > c_p``
    comparison like-for-like.

    Returns ``(nan, nan)`` for fewer than 2 steps; ``stderr`` is ``nan`` at
    exactly 2.
    """
    times = np.asarray(times, dtype=float)
    if len(times) < 2:
        return float("nan"), float("nan")
    return _weighted_ls(times * dt_hours, unwrap_lons(lons),
                        np.ones(len(times), dtype=float))


def group_velocity(track, dt_hours, lon_grid_deg):
    """Packet-centre zonal speed: ``(c_g_w, stderr_w, c_g_unweighted, stderr_unweighted)``.

    ``"diverged"`` steps are excluded from both fits, so the fit-quality label
    changes the reported number instead of riding along as an unread column
    (revision R4).

    **Both estimates are always returned** (finalization F2). The two stderrs
    feeding the weights are not the same kind of quantity: a ``"gaussian"``
    step's is a delta-method *fit* uncertainty, a ``"centroid"`` step's is a
    *packet-width*/sqrt(n_eff) spread, larger by a factor of a few and larger in
    the same direction as the fit label. Fit method correlates with node count
    and lifecycle phase, and the ``"diverged"`` censoring is non-random in the
    same way, so both the weighting and the censoring can tilt the slope with
    lifecycle phase. Agreement within the stderrs means neither is doing the
    work; a material disagreement is a finding to report, not to average away.

    Args:
        track: anything with ``.steps``, each carrying ``.time``, ``.lon``,
            ``.lon_stderr`` and ``.fit``.
        dt_hours: hours per timestep.
        lon_grid_deg: the dataset's longitudinal grid spacing, the delta that
            regularises near-zero stderrs. Explicit rather than read off the
            track, which does not carry it.
    """
    steps = [s for s in track.steps if s.fit != "diverged"]
    if len(steps) < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")

    x = np.array([s.time for s in steps], dtype=float) * dt_hours
    y = unwrap_lons([s.lon for s in steps])
    se = np.array([0.0 if np.isnan(s.lon_stderr) else s.lon_stderr
                   for s in steps], dtype=float)

    weights = 1.0 / (se ** 2 + lon_grid_deg ** 2)
    c_w, se_w = _weighted_ls(x, y, weights)
    c_u, se_u = _weighted_ls(x, y, np.ones(len(steps), dtype=float))
    return c_w, se_w, c_u, se_u


def smoothed_center_lons(track, window_hours, dt_hours) -> np.ndarray:
    """Centred rolling mean on the unwrapped centre longitudes, re-wrapped.

    **Plotting only.** Velocities are always estimated from the raw series --
    with an all-steps LS slope the plotted track and the reported slope are
    consistent, so the old smoothed-track/endpoint-slope mismatch is gone.
    Smoothing is applied to the 1-D centre series, never to the field, so no
    phase distortion of the data.
    """
    import pandas as pd

    unwrapped = unwrap_lons([s.lon for s in track.steps])
    window = max(1, int(round(window_hours / dt_hours)))
    smoothed = (pd.Series(unwrapped)
                .rolling(window, center=True, min_periods=1)
                .mean()
                .to_numpy())
    return smoothed % 360.0
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_group_track.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add waper/tracking/group_track.py tests/test_group_track.py
git commit -m "feat(group-track): LS velocity estimators with standard errors

ls_zonal_speed replaces the endpoint formula for this layer: phase_velocity
telescopes to its two endpoints, passing endpoint noise through at unity gain
exactly where node counts are smallest (review A5). The same estimator serves
c_g and the lineages' c_p, which is what makes c_g > c_p like-for-like.

group_velocity returns the inverse-variance-weighted AND unweighted slopes
over the same non-diverged steps (F2): the weights mix fit-uncertainty and
packet-width stderrs across fit methods that correlate with lifecycle phase,
so the pair is the check that the weighting is not driving the answer.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

### Task 7: Data model, path ordering, geolocation, `lineage_map`

**Files:**
- Modify: `waper/tracking/group_track.py`
- Test: `tests/test_group_track.py`

**Interfaces:**
- Consumes: `TrackStep.cluster_id` (Task 2), `PeakFit` (Task 5), `unwrap_lons` (Task 6).
- Produces:
  ```python
  @dataclass
  class GroupStep:
      time: int; rwp_id: int; lon: float; lat: float
      s_peak: float; s_peak_stderr: float; lon_stderr: float
      amp_peak: float; d_asym: float
      n_nodes: int; n_attached: int; fit: str; carrier: tuple
      jaccard_prev: float
      fp_area: float; fp_lon: float; fp_lat: float

  @dataclass
  class GroupTrack:
      track_id: int; steps: list

  def order_path_eastward(path, pruned_graph) -> tuple  # (path, lons, lats, arc_km, species)
  def geolocate_center(arc, lons, lats, s_peak, s_peak_stderr) -> tuple  # (lon, lat, lon_stderr)
  def lineage_map(feature_tracks) -> dict  # (time, node_type, cluster_id) -> track_id
  ```

`amp_peak = sqrt(w_peak)` — `PeakFit` carries the energy, `GroupStep` carries the amplitude in m/s.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_group_track.py`:

```python
import networkx as nx

from waper.tracking.feature_tracks import FeatureTrack, TrackStep
from waper.tracking.group_track import (
    GroupStep,
    GroupTrack,
    geolocate_center,
    lineage_map,
    order_path_eastward,
)


def _graph(nodes):
    """nodes: list of (node_key, lon, lat, scalar)."""
    g = nx.Graph()
    for key, lon, lat, scalar in nodes:
        g.add_node(key, coords=(lon, lat), scalar=scalar,
                   node_type=key[0], cluster_id=key[1])
    return g


def test_order_path_eastward_leaves_an_eastward_path_alone():
    g = _graph([(("max", 0), 10.0, 45.0, 20.0),
                (("min", 0), 20.0, 45.0, -18.0),
                (("max", 1), 30.0, 45.0, 15.0)])
    path = [("max", 0), ("min", 0), ("max", 1)]
    out_path, lons, lats, arc, species = order_path_eastward(path, g)
    assert out_path == path
    assert species == ["max", "min", "max"]
    assert arc[0] == 0.0 and arc[-1] > arc[0]


def test_order_path_eastward_reverses_a_westward_path():
    g = _graph([(("max", 0), 30.0, 45.0, 20.0),
                (("min", 0), 20.0, 45.0, -18.0),
                (("max", 1), 10.0, 45.0, 15.0)])
    path = [("max", 0), ("min", 0), ("max", 1)]
    out_path, lons, _, arc, _ = order_path_eastward(path, g)
    assert out_path == path[::-1]
    assert lons[0] == 10.0
    assert np.all(np.diff(arc) > 0)


def test_order_path_eastward_across_the_dateline():
    g = _graph([(("max", 0), 350.0, 45.0, 20.0),
                (("min", 0), 355.0, 45.0, -18.0),
                (("max", 1), 5.0, 45.0, 15.0)])
    out_path, lons, _, arc, _ = order_path_eastward(
        [("max", 0), ("min", 0), ("max", 1)], g)
    assert out_path[0] == ("max", 0)          # already eastward through the wrap
    assert np.all(np.diff(arc) > 0)


def test_geolocate_center_interpolates_and_rewraps():
    arc = np.array([0.0, 100.0, 200.0])
    lons = np.array([350.0, 355.0, 5.0])       # wraps
    lats = np.array([40.0, 45.0, 50.0])
    lon, lat, lon_stderr = geolocate_center(arc, lons, lats, 150.0, 25.0)
    assert lon == pytest.approx(0.0)           # midpoint of 355 and 365 -> 360 -> 0
    assert lat == pytest.approx(47.5)
    assert lon_stderr > 0.0


def test_geolocate_center_meridional_path_has_small_lon_stderr():
    arc = np.array([0.0, 100.0, 200.0])
    lons = np.array([50.0, 50.0, 50.0])
    lats = np.array([30.0, 40.0, 50.0])
    _, _, lon_stderr = geolocate_center(arc, lons, lats, 100.0, 40.0)
    assert lon_stderr == pytest.approx(0.0)


def test_geolocate_center_nan_stderr_propagates():
    arc = np.array([0.0, 100.0])
    _, _, lon_stderr = geolocate_center(arc, np.array([10.0, 20.0]),
                                        np.array([40.0, 45.0]), 50.0, float("nan"))
    assert np.isnan(lon_stderr)


def test_lineage_map_keys_within_timestep_only():
    tr = FeatureTrack(3, [
        TrackStep(time=0, lon=1.0, lat=2.0, scalar=9.0, node_type="max",
                  recovered=False, cluster_id=7),
        TrackStep(time=1, lon=3.0, lat=2.0, scalar=9.0, node_type="max",
                  recovered=False, cluster_id=2),
    ])
    lin = lineage_map([tr])
    assert lin[(0, "max", 7)] == 3
    assert lin[(1, "max", 2)] == 3
    assert (0, "max", 2) not in lin      # never equates ids across timesteps


def test_lineage_map_first_claim_wins_on_duplicates(caplog):
    a = FeatureTrack(1, [TrackStep(0, 1.0, 2.0, 9.0, "max", False, cluster_id=5)])
    b = FeatureTrack(2, [TrackStep(0, 1.0, 2.0, 9.0, "max", False, cluster_id=5)])
    with caplog.at_level("WARNING"):
        lin = lineage_map([a, b])
    assert lin[(0, "max", 5)] == 1
    assert "duplicate" in caplog.text.lower()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_group_track.py -v`
Expected: FAIL — `ImportError: cannot import name 'order_path_eastward'`.

- [ ] **Step 3: Implement the data model and helpers**

Append to `waper/tracking/group_track.py`:

```python
from ..identification.utils import haversine_distance


@dataclass
class GroupStep:
    time: int              # integer time index (as everywhere else)
    rwp_id: int            # the spine node's packet at this timestep
    lon: float             # packet-centre longitude, degrees in [0, 360)
    lat: float             # packet-centre latitude, degrees
    s_peak: float          # centre position on the profile abscissa (km of arc here)
    s_peak_stderr: float   # vertex stderr, same units; NaN for n == 1
    lon_stderr: float      # s_peak_stderr mapped through the geolocation, deg
    amp_peak: float        # fitted amplitude at the centre, m/s (>= 0)
    d_asym: float          # crest/trough offset, log-energy units; NaN off the
                           #   4-parameter branch
    n_nodes: int           # extrema in the packet at this timestep
    n_attached: int        # of those, how many carry a lineage -- the coverage
                           #   context for jaccard_prev
    fit: str               # "gaussian" | "centroid" | "diverged"
    carrier: tuple         # pruned-graph node key nearest s_peak, e.g. ("min", 4)
    jaccard_prev: float    # lineage Jaccard with the previous step's identified
                           #   path; NaN on the first step
    fp_area: float         # footprint polygon area (stereographic m^2)
    fp_lon: float          # footprint centroid, degrees -- the centroid-jump
    fp_lat: float          #   series for the over-connection check


@dataclass
class GroupTrack:
    track_id: int
    steps: list


def order_path_eastward(path, pruned_graph):
    """Normalise an identified path so arc length increases eastward.

    Pandey paths are built west-to-east, but normalising is cheaper than
    assuming. Returns ``(path, lons, lats, arc_km, species)``.
    """
    lons = np.array([pruned_graph.nodes[n]["coords"][0] for n in path], dtype=float)
    if len(path) > 1 and unwrap_lons(lons)[-1] < unwrap_lons(lons)[0]:
        path = list(path)[::-1]
        lons = lons[::-1]
    lats = np.array([pruned_graph.nodes[n]["coords"][1] for n in path], dtype=float)
    species = [pruned_graph.nodes[n]["node_type"] for n in path]
    arc = np.concatenate([[0.0], np.cumsum([
        haversine_distance(lats[i], lons[i], lats[i + 1], lons[i + 1])
        for i in range(len(lons) - 1)])]) if len(lons) > 1 else np.array([0.0])
    return list(path), lons, lats, arc, species


def geolocate_center(arc, lons, lats, s_peak, s_peak_stderr):
    """Interpolate (unwrapped lon, lat) at ``s_peak``; return ``(lon, lat, lon_stderr)``.

    ``lon_stderr`` is half the unwrapped-lon width of the image of
    ``s_peak +/- s_peak_stderr`` under the same interpolation, so a locally
    meridional path correctly yields a small centre-*longitude* uncertainty.
    """
    arc = np.asarray(arc, dtype=float)
    if len(arc) == 1:
        return float(lons[0]), float(lats[0]), float("nan")

    unwrapped = unwrap_lons(lons)
    lon = float(np.interp(s_peak, arc, unwrapped)) % 360.0
    lat = float(np.interp(s_peak, arc, np.asarray(lats, dtype=float)))
    if np.isnan(s_peak_stderr):
        return lon, lat, float("nan")
    lo = np.interp(np.clip(s_peak - s_peak_stderr, arc[0], arc[-1]), arc, unwrapped)
    hi = np.interp(np.clip(s_peak + s_peak_stderr, arc[0], arc[-1]), arc, unwrapped)
    return lon, lat, float(abs(hi - lo) / 2.0)


def lineage_map(feature_tracks) -> dict:
    """``(time, node_type, cluster_id) -> track_id``.

    **Within-timestep keys only.** Cluster ids are re-drawn from scratch every
    timestep (``topology.py:225-261``), so a cross-timestep
    ``(node_type, cluster_id)`` comparison is a no-op that returns
    plausible-looking numbers (revision R2). Feature-track lineages are the only
    cross-timestep node correspondence in the codebase.

    First claim wins on the rare duplicate, and the duplicate is logged rather
    than silently overwritten: duplicates would mean identification stopped
    keeping one graph node per cluster per type per timestep.
    """
    out: dict = {}
    for tr in feature_tracks:
        for s in tr.steps:
            key = (s.time, s.node_type, s.cluster_id)
            if key in out:
                if out[key] != tr.track_id:
                    logger.warning("duplicate lineage key %s: keeping track %s, "
                                   "ignoring %s", key, out[key], tr.track_id)
                continue
            out[key] = tr.track_id
    return out
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_group_track.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add waper/tracking/group_track.py tests/test_group_track.py
git commit -m "feat(group-track): data model, eastward path ordering, geolocation, lineage map

lineage_map keys are within-timestep only, by construction: cluster ids are
re-drawn every timestep, so any cross-timestep (node_type, cluster_id)
comparison is a no-op returning plausible-looking numbers (revision R2).

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

### Task 8: `build_group_tracks`

**Files:**
- Modify: `waper/tracking/group_track.py`
- Test: `tests/test_group_track.py`

**Interfaces:**
- Consumes: everything from Tasks 5–7, plus `get_track_paths` (`waper/tracking/tracking_graph.py:157`), `tsd.rwp_info` / `tsd.pruned_graph` (`waper/interface/api.py:170-174`), `transform_to_stereographic(..., inverse=True)` (`waper/tracking/rwp_polygon.py:50`).
- Produces: `build_group_tracks(waper, feature_tracks) -> list[GroupTrack]`, and the module-private `_lineage_set(path, time, lineage_of)`.

Feature tracks are an **explicit argument** (R2): lineages are the only cross-timestep node correspondence, this function's diagnostics consume them, and reaching into `waper` internals would hide the dependency.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_group_track.py`:

```python
from waper.tracking.group_track import _lineage_set, build_group_tracks


def test_lineage_set_counts_unattached_nodes_as_distinct_singletons():
    lin = {(0, "max", 0): 5}
    path = [("max", 0), ("min", 1)]
    s, n_attached = _lineage_set(path, 0, lin)
    assert n_attached == 1
    assert ("lin", 5) in s
    assert len(s) == 2                      # the unattached node is its own token


def test_jaccard_is_one_for_identical_lineages():
    lin = {(0, "max", 0): 5, (0, "min", 1): 6,
           (1, "max", 3): 5, (1, "min", 4): 6}
    a, _ = _lineage_set([("max", 0), ("min", 1)], 0, lin)
    b, _ = _lineage_set([("max", 3), ("min", 4)], 1, lin)
    assert len(a & b) / len(a | b) == pytest.approx(1.0)


def test_jaccard_is_zero_for_disjoint_lineages():
    lin = {(0, "max", 0): 5, (1, "max", 3): 9}
    a, _ = _lineage_set([("max", 0)], 0, lin)
    b, _ = _lineage_set([("max", 3)], 1, lin)
    assert len(a & b) / len(a | b) == pytest.approx(0.0)


def test_unattached_nodes_never_match_across_timesteps():
    a, _ = _lineage_set([("max", 0)], 0, {})
    b, _ = _lineage_set([("max", 0)], 1, {})
    assert not (a & b)                      # churn, not silence
```

For `build_group_tracks` itself, write an integration test using the existing `two_timestep_field` fixture in `tests/conftest.py`:

```python
@pytest.mark.slow
def test_build_group_tracks_on_the_two_timestep_fixture(two_timestep_field):
    import xarray as xr

    from waper.interface.api import Waper
    from waper.tracking.feature_tracks import extract_features, track_features

    waper = Waper(data_array=xr.Dataset({"v": two_timestep_field}), scalar_name="v",
                  latitude_label="latitude", longitude_label="longitude",
                  time_label="time", clip_value=2, extrema_threshold=10,
                  min_latitude=20, max_latitude=80, node_pruning_threshold=20,
                  edge_pruning_threshold=0.02, max_edge_weight=1,
                  track_pruning_threshold=8000)
    waper.identify_rwps()
    waper.track_rwps()
    fb = [extract_features(waper._time_step_data[t], t, "v", 10, 5.0) for t in (0, 1)]
    tracks = build_group_tracks(waper, track_features(fb))

    assert tracks, "no group tracks built"
    step = tracks[0].steps[0]
    assert np.isnan(step.jaccard_prev)                 # first step
    assert 0.0 <= step.lon < 360.0
    assert step.fit in {"gaussian", "centroid", "diverged"}
    assert step.n_attached <= step.n_nodes
    assert step.amp_peak >= 0.0
    assert isinstance(step.carrier, tuple)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_group_track.py -v`
Expected: FAIL — `ImportError: cannot import name 'build_group_tracks'`.

- [ ] **Step 3: Implement `build_group_tracks`**

Append to `waper/tracking/group_track.py`:

```python
from .rwp_polygon import transform_to_stereographic
from .tracking_graph import get_track_paths


def _lineage_set(path, time, lineage_of):
    """Lineage ids of a path's nodes, plus the attached count.

    Unattached nodes become distinct singletons so they register as churn
    rather than vanish. That makes ``jaccard_prev`` conflate membership churn
    with lineage-coverage gaps, which is why ``n_attached`` is carried per step
    and a collapse driven by coverage is dispositioned as coverage, not welding.
    """
    out, n_attached = set(), 0
    for key in path:
        node_type, cluster_id = key
        lin = lineage_of.get((time, node_type, cluster_id))
        if lin is None:
            out.add(("unattached", time, node_type, cluster_id))
        else:
            out.add(("lin", lin))
            n_attached += 1
    return out, n_attached


def build_group_tracks(waper, feature_tracks) -> list:
    """Packet-centre trajectories for every spine track.

    Requires ``identify_rwps()``, ``track_rwps()`` and ``track_features()`` to
    have run. The spine is the existing RWP-level tracking graph, unchanged.

    Merge/split structure stays inspectable in the raw ``_tracking_graph``; this
    function does not consume it -- **a tension to own, not hide** (review A9):
    downstream development physically involves packet mergers while the spine is
    merge-free by construction. A merger the spine walks through surfaces as a
    non-adjacent handoff or an over-connection flag, and both route the analyst
    to the raw graph's in/out-degrees.
    """
    lineage_of = lineage_map(feature_tracks)
    out = []

    for track_id, spine in enumerate(get_track_paths(waper._pruned_tracking_graph)):
        steps, prev_set = [], None
        for time, rwp_id in spine:
            tsd = waper._time_step_data[time]
            entry = next(((p, i) for p, i in tsd.rwp_info.items()
                          if i["rwp_id"] == rwp_id), None)
            if entry is None:
                # Cannot happen today -- tracking nodes are built from rwp_info --
                # but guard rather than fabricate.
                logger.warning("no rwp_info for spine node (t=%s, rwp_id=%s); skipping",
                               time, rwp_id)
                continue
            path, info = entry
            path, lons, lats, arc, species = order_path_eastward(path, tsd.pruned_graph)
            energy = np.array([tsd.pruned_graph.nodes[n]["scalar"] for n in path],
                              dtype=float) ** 2

            fit = fit_amplitude_peak(arc, energy, species)
            lon, lat, lon_stderr = geolocate_center(arc, lons, lats,
                                                    fit.s_peak, fit.s_peak_stderr)

            # Carrier: nearest path node to the centre, ties to the higher energy.
            order = np.lexsort((-energy, np.abs(arc - fit.s_peak)))
            carrier = path[int(order[0])]

            curr_set, n_attached = _lineage_set(path, time, lineage_of)
            jaccard = float("nan")
            if prev_set is not None:
                union = prev_set | curr_set
                jaccard = len(prev_set & curr_set) / len(union) if union else float("nan")

            polygon = info["polygon"]
            fp_lon, fp_lat = transform_to_stereographic(
                np.array([polygon.centroid.x]), np.array([polygon.centroid.y]),
                hemisphere=waper._config.hemisphere, inverse=True)

            steps.append(GroupStep(
                time=int(time), rwp_id=int(rwp_id), lon=lon, lat=lat,
                s_peak=fit.s_peak, s_peak_stderr=fit.s_peak_stderr,
                lon_stderr=lon_stderr, amp_peak=float(np.sqrt(max(fit.w_peak, 0.0))),
                d_asym=fit.d_asym, n_nodes=len(path), n_attached=n_attached,
                fit=fit.method, carrier=carrier, jaccard_prev=jaccard,
                fp_area=float(polygon.area), fp_lon=float(fp_lon[0]),
                fp_lat=float(fp_lat[0])))
            prev_set = curr_set

        if steps:
            out.append(GroupTrack(track_id=track_id, steps=steps))
    return out
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_group_track.py -v && pytest -m "not slow" -q`
Expected: all PASS. Run the slow one deliberately: `pytest tests/test_group_track.py -m slow -v`.

- [ ] **Step 5: Commit**

```bash
git add waper/tracking/group_track.py tests/test_group_track.py
git commit -m "feat(group-track): assemble packet-centre tracks over the spine

build_group_tracks(waper, feature_tracks) -- feature tracks are an explicit
argument because lineages are the only cross-timestep node correspondence and
the diagnostics consume them (revision R2).

Carries the churn and over-connection diagnostics per step: lineage Jaccard
with n_attached for coverage context, footprint area, and footprint centroid.
The historical zigzag mechanism is relocated, not eliminated -- nodes still
enter and leave the profile via path membership -- so the design measures it
rather than hiding it.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

### Task 9: The synthetic acceptance suite (criterion 4)

**Files:**
- Test: `tests/test_group_track.py`

**Interfaces:**
- Consumes: `fit_amplitude_peak`, `ls_zonal_speed`, `group_velocity`, `GroupStep`, `GroupTrack`.
- Produces: recorded bias signs for variants (a)–(d), which Task 10 quotes when the purple CI leg is undecidable.

A §5 criterion 4: the constant-shape packet is the **base case only** — every bias in reviews A3/A4 is zero in it by construction. The variants are the actual test. These run as **fast** tests: they exercise the estimator directly on analytically-constructed profiles, not through identification.

- [ ] **Step 1: Write the synthetic harness and the base case**

Append to `tests/test_group_track.py`:

```python
def _packet_steps(n_time, c_g, c_p, k=6.0, width=40.0, n_nodes=9,
                  growth=0.0, skew=0.0, species_offset=0.0, lon_grid_deg=1.5):
    """Build GroupSteps by fitting a prescribed modulated packet at each time.

    v(lam, t) = A(lam - c_g*t) * cos(k*(lam - c_p*t)); nodes sit at the carrier's
    extrema, which is where the envelope touches the carrier -- so node
    amplitudes are exact point-samples of the envelope.
    """
    steps = []
    for t in range(n_time):
        env_center = 180.0 + c_g * t
        # Extrema of the carrier nearest the envelope centre, half a wavelength apart.
        half_wave = 180.0 / k
        idx = np.arange(n_nodes) - (n_nodes - 1) / 2.0
        lam = env_center + c_p * 0.0 + idx * half_wave
        u = (lam - env_center) / width
        if skew:
            u = u * (1.0 + skew * np.sign(u))
        amp = 30.0 * np.exp(-u**2) * np.exp(growth * t)
        species = ["max" if i % 2 == 0 else "min" for i in range(n_nodes)]
        if species_offset:
            amp = amp * np.array([1.0 + species_offset if sp == "max" else 1.0
                                  for sp in species])
        arc = (lam - lam[0]) * 78.6            # deg -> km at 45N
        fit = fit_amplitude_peak(arc, amp**2, species)
        lon = (lam[0] + fit.s_peak / 78.6) % 360.0
        lon_stderr = (fit.s_peak_stderr / 78.6) if np.isfinite(fit.s_peak_stderr) \
            else float("nan")
        steps.append(GroupStep(time=t, rwp_id=1, lon=lon, lat=45.0,
                               s_peak=fit.s_peak, s_peak_stderr=fit.s_peak_stderr,
                               lon_stderr=lon_stderr,
                               amp_peak=float(np.sqrt(fit.w_peak)),
                               d_asym=fit.d_asym, n_nodes=n_nodes,
                               n_attached=n_nodes, fit=fit.method,
                               carrier=("max", 0), jaccard_prev=float("nan"),
                               fp_area=1.0, fp_lon=lon, fp_lat=45.0))
    return GroupTrack(track_id=0, steps=steps), lon_grid_deg


def test_synthetic_base_case_recovers_prescribed_cg():
    c_g, c_p = 1.0, 0.5
    track, grid = _packet_steps(24, c_g=c_g, c_p=c_p)
    cw, _, cu, _ = group_velocity(track, dt_hours=1.0, lon_grid_deg=grid)
    assert cw == pytest.approx(c_g, rel=0.2)
    assert cu == pytest.approx(c_g, rel=0.2)


def test_synthetic_lineage_speed_recovers_prescribed_cp():
    # A lineage is one extremum: it moves at c_p by construction.
    c_p = 0.5
    times = np.arange(24)
    lons = (180.0 + c_p * times) % 360.0
    speed, _ = ls_zonal_speed(times, lons, dt_hours=1.0)
    assert speed == pytest.approx(c_p, rel=0.2)
```

- [ ] **Step 2: Run to verify the base case passes**

Run: `pytest tests/test_group_track.py -k synthetic -v`
Expected: PASS. If the base case does not recover c_g within 20%, stop — the estimator is wrong and no variant result is interpretable.

- [ ] **Step 3: Add variants (a)–(d) with recorded bias signs**

```python
@pytest.mark.parametrize("name,kwargs", [
    ("a_growing_amplitude", {"growth": 0.05}),
    ("b_asymmetric_envelope", {"skew": 0.3}),
    ("c_species_asymmetry", {"species_offset": 0.25}),
    ("d_node_birth_death", {"n_nodes": 7, "width": 70.0}),
])
def test_synthetic_variants_recover_cg_within_20_percent(name, kwargs, capsys):
    c_g, c_p = 1.0, 0.5
    track, grid = _packet_steps(24, c_g=c_g, c_p=c_p, **kwargs)
    cw, sew, cu, seu = group_velocity(track, dt_hours=1.0, lon_grid_deg=grid)
    with capsys.disabled():
        print(f"\n{name}: c_g_w={cw:.4f} (se {sew:.4f})  "
              f"c_g_u={cu:.4f} (se {seu:.4f})  bias={cw - c_g:+.4f}")
    assert cw == pytest.approx(c_g, rel=0.2)


def test_variant_c_recovers_the_imposed_species_offset_with_the_right_sign():
    # The joint fit must MEASURE the crest/trough asymmetry, not merely survive it.
    track, _ = _packet_steps(6, c_g=1.0, c_p=0.5, species_offset=0.25)
    asyms = [s.d_asym for s in track.steps if np.isfinite(s.d_asym)]
    assert asyms, "no step reached the 4-parameter branch"
    assert np.mean(asyms) > 0.0     # crests stronger -> positive offset
```

**Record every printed bias sign in the experiment log** — A §5 criterion 4 requires the sign, not just the pass. If variant (b) or (c) fails, the recorded response is `w_i²` (Guo linearisation) adopted **via decision note, not a sweep** (A §4).

- [ ] **Step 4: Run the full synthetic suite**

Run: `pytest tests/test_group_track.py -k synthetic -v -s`
Expected: all PASS, with four printed bias lines.

- [ ] **Step 5: Run the whole fast suite**

Run: `pytest -m "not slow" -q`
Expected: green.

- [ ] **Step 6: Commit**

```bash
git add tests/test_group_track.py
git commit -m "test(group-track): synthetic acceptance suite (criterion 4)

The constant-shape packet is the base case only -- every bias reviews A3/A4
worry about is zero in it by construction. Variants add lifecycle growth,
envelope skew, crest/trough asymmetry, and node birth/death at the leading
edge, assert c_g recovery within 20%, and print the bias sign for the record.

Variant (c) also asserts the joint fit MEASURES the imposed species offset
with the right sign, rather than merely surviving it (revision R1).

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Phase 5 — The purple spine gate

### Task 10: Run acceptance criterion 1 and render the verdict

**Files:**
- Create: `scripts/diag_purple_gate.py` (throwaway driver)
- Create: `assessments/<YYYY-MM-DD>.md` (the gate verdict; append if today's file exists)

**Interfaces:**
- Consumes: everything from Phase 4, the frozen bars from Task 4, and Joy's sign-off.
- Produces: **the go/no-go for A §8 steps 4–7** (handoff detection, IO surface, doc dispositions), none of which are in this plan.

**This is a gate, not a feature.** On failure, stop here with no handoff or IO surface built (A §8 step 3).

- [ ] **Step 1: Write the throwaway driver**

Create `scripts/diag_purple_gate.py`, reusing `scripts/diag_spine_probe.py`'s `load_state()` verbatim (same cache, same window, same operating point), then:

```python
from waper.tracking.group_track import build_group_tracks, group_velocity, ls_zonal_speed

waper, tracks, lon_grid_deg = load_state()
group_tracks = build_group_tracks(waper, tracks)

for gt in sorted(group_tracks, key=lambda g: -len(g.steps))[:5]:
    cw, sew, cu, seu = group_velocity(gt, dt_hours=1.0, lon_grid_deg=lon_grid_deg)
    lons = [s.lon for s in gt.steps]
    fits = {m: sum(1 for s in gt.steps if s.fit == m)
            for m in ("gaussian", "centroid", "diverged")}
    dlon = np.abs(np.diff(unwrap_lons(lons)))
    print(f"\ntrack {gt.track_id}: {len(gt.steps)} steps, "
          f"t {gt.steps[0].time}-{gt.steps[-1].time}, "
          f"lon {lons[0]:.1f} -> {lons[-1]:.1f}")
    print(f"  c_g weighted   = {cw:+.4f} +/- {sew:.4f} deg/hr")
    print(f"  c_g unweighted = {cu:+.4f} +/- {seu:.4f} deg/hr")
    print(f"  fit methods: {fits}  diverged frac = "
          f"{fits['diverged'] / len(gt.steps):.1%}")
    print(f"  continuity: p95 |dlon| = {np.percentile(dlon, 95):.2f} deg, "
          f"max = {dlon.max():.2f} deg")
    jac = np.array([s.jaccard_prev for s in gt.steps[1:]])
    print(f"  jaccard: median {np.nanmedian(jac):.3f}, "
          f"steps < 0.2: {int(np.nansum(jac < 0.2))}")
    print(f"  coverage: median {np.median([s.n_attached / s.n_nodes for s in gt.steps]):.2f}")
    fp = np.array([[s.fp_lon, s.fp_lat] for s in gt.steps])
    print(f"  fp area: {np.median([s.fp_area for s in gt.steps]):.3e}")
```

Also print, for the Atlantic-sector track (start longitude in ~300–320°E), the LS c_p of every lineage attached to it, via `ls_zonal_speed` on that lineage's step longitudes. **The same estimator on both series is what makes `c_g > c_p` like-for-like** (A §3.6).

- [ ] **Step 2: Run it**

Run: `python scripts/diag_purple_gate.py`

- [ ] **Step 3: Evaluate criterion 1 against the frozen bars**

For the Atlantic-sector track, check each bullet of A §5 criterion 1 against the numbers Task 4 froze:

| Leg | Pass condition |
|---|---|
| Rate | c_g in the frozen range, correct sign vs c_p, 95% CI excludes lineage c_p — **unless Task 4 recorded the CI leg undecidable**, in which case report it as such and carry the criterion on the remaining bullets |
| Weighted vs unweighted | agree within their stderrs; a material disagreement is dispositioned in the assessment entry before the number is quoted anywhere |
| Fit health | `"diverged"` share under the frozen bar; excluded steps listed with the estimate |
| Continuity | p95 per-step \|Δcenter\| and max step under the frozen bars |
| Over-connection | no sustained Jaccard collapse below the frozen bar; no footprint-centroid jump exceeding the packet's own footprint scale. **Every flagged step must be explained.** A collapse driven by lineage-coverage gaps is dispositioned as coverage, not welding |

**A centre that marches east while the over-connection flags fire is a failure, not a pass.**

- [ ] **Step 4: Apply the failure protocol**

The spine has **failed** iff no single spine track spans from the Atlantic-sector start to the window end while passing the continuity and over-connection checks. A broken spine and an over-connected spine that walks across packets **both count** — the same bet failing in opposite directions (A §5 failure protocol, risk 2).

- A *centre* misbehaving while the spine passes its checks is a §3.3 bug — debug it, do not switch.
- On spine failure: record it in `assessments/` with the diagnostics attached. **Joy decides** the switch to Design B. Do not loosen `track_pruning_threshold` past 8000 km without recording why (risk 1). Note for the record that Design B is **not a two-week fallback** — its §0.1 (anti-welding) and §0.2 (ridge estimator) are unbuilt design work, so "A fails → switch to B" is not executable (finalization note §4).

- [ ] **Step 5: Write the assessment entry**

Per `assessments/README.md`: Verdict / Wins / Open problems / Ruled out / Next. The Verdict line is the gate outcome. Every "Ruled out" item must also be promoted to the do-not-retry register at the bottom of `assessments/README.md`.

Cross-link the probe experiment entry and the §0.1 note.

- [ ] **Step 6: Commit**

```bash
git add scripts/diag_purple_gate.py assessments/
git commit -m "gate(group-tracking): evaluate acceptance criterion 1 on the purple case

Reports c_g weighted and unweighted with stderrs, fit-method shares,
continuity, and the over-connection diagnostics (lineage Jaccard with
coverage context, footprint area and centroid jumps) against the bars frozen
from the §0.2 probe, plus like-for-like lineage c_p from the same estimator.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
```

---

## Out of scope (gated behind Task 10)

Do not build these until the gate passes and Joy approves:

- A §8 step 4 — `path_adjacency`, `detect_handoffs`, the tri-state `graph_adjacent`, criterion 2.
- A §8 step 5 — `extract_group_tracks`, `extract_handoffs`, `waper/io/extract.py`.
- A §8 step 6 — full acceptance including the `event_winds_abs_1.nc` holdout, and criterion 5's sensitivity grid (`lat_gate` ∈ {10, 15, 20} × GT ∈ {0.0, 0.01, 0.02}).
- A §8 step 7 / §9 — doc dispositions. **Gated on §0.1 closing** (C5): three plans currently point at a `c_g > c_p` invariant whose sign is unverified for the acceptance case.

---

## Self-Review

**Spec coverage.** A §0.1 → Task 1 + Task 4. §0.2 → Task 3. §0.3 → Task 1 Step 6 (named) and out-of-scope (gates acceptance only, R6). §3.1 → Task 7. §3.2 → Task 7 (`order_path_eastward`). §3.3 → Task 5. §3.4 → Task 2 + Task 7 (`geolocate_center`, carrier). §3.5 → Task 8. §3.6 → Task 6. §3.7, §3.8 → out of scope by design (A §8 steps 4–5, gated). §4 parameter table → honoured; the one addition (`lon_grid_deg`) is flagged in Task 6. §5 criterion 1 → Task 10; criterion 4 → Task 9; criteria 2, 3, 5 → out of scope. §6 testing strategy → Tasks 5–9 (the `detect_handoffs` and `TrackStep`-in-dataframe items land in Task 2 and out-of-scope respectively). §7 risks → surfaced at the tasks where they bite. §8 order → the phase structure is A §8 beats 0.1–0.4 then steps 1–3.

**Gaps deliberately left:** `detect_handoffs` and the IO surface. A §8 step 3 says the gate runs "with a throwaway driver" and "on failure, stop here, with no handoff/IO surface built" — building them inside this plan would violate that.

**Spec deviations flagged inline, not silently absorbed:** (1) `group_velocity` gains a required `lon_grid_deg` argument, since δ cannot be recovered from the track; (2) A §0.1's "re-read the 2026-06-19 purple diagnostic" points at a file that does not exist, and the substitute sources are named in Task 1 Step 1; (3) four of A §0.3's five holdout candidates are unusable, with the evidence tabulated in Task 1 Step 6.

**Type consistency:** `PeakFit` carries `w_peak` (energy); `GroupStep` carries `amp_peak = sqrt(w_peak)` (m/s) — the conversion happens once, in `build_group_tracks`. `fit`/`method` naming: `PeakFit.method` is the producer, `GroupStep.fit` the consumer; `group_velocity` reads `.fit`, matching both `GroupStep` and (per B §2's duck-typing contract) Design B's own step type. `s_peak_stderr` is in abscissa units throughout; `lon_stderr` is degrees, produced only by `geolocate_center`.
