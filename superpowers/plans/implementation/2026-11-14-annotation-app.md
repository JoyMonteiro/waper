# Packet Annotation App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Panel app in `waper` for drawing wave packets as polygon tracks on maps, auditing
LLM labels, and adjudicating LLM disagreements, writing everything to `benchmarks/annotations/*.jsonl`.

**Architecture:** All logic lives in a new pure-Python package `waper/annotation/` (label
model, keyframe interpolation, JSONL store, window registry with holdout lock, audit sampling,
Hovmöller, seeds, and an editing session). It is fully tested without a browser. The Panel
screen `waper/interface/annotator.py` is a thin layer over `AnnotationSession`: a GeoViews map
with Bokeh `PolyDraw`/`PolyEdit`, a time slider, and a Hovmöller strip with a `Tap` stream.

**Tech Stack:** Python 3.12, xarray, shapely 2.1, scipy, pyproj/cartopy, Panel 1.9, HoloViews
1.22, GeoViews, Bokeh 3.9, pytest.

**Spec:** `superpowers/plans/design/2026-11-14-annotation-app-design.md` (read it first; it
holds the why, the modes table and the anti-goals).

## Global Constraints

- No new dependencies. Everything used is already in `pyproject.toml` `dependencies`.
- Do not import from `waper/interface/explorer.py` or modify it.
- Polygons are stored in polar-stereographic metres, `waper.interface.projections.polygon_crs(hemisphere)`; a window is in one hemisphere (`"north"` / `"south"`).
- Holdout seal: dates on or after `2025-01-01`; `validation.nc` SH (any date); `validation.nc` NH in March 2024; `event_winds_abs_1.nc` (any date).
- Gold windows never show seeds, tracker output or envelope fields; sealed windows never show seeds or tracker output, even when unlocked.
- Default frame cadence 6 h; default Hovmöller band 30–70° in the window's hemisphere; audit fraction 0.15.
- Label files: `benchmarks/annotations/<window_id>.<role>.jsonl`, roles `gold`, `seeded`, `llm`, `audit`, `adjudicated`; unlock log `benchmarks/annotations/unlocks.jsonl`; `SCHEMA_VERSION = 1`.
- Test-first. Run `pytest` directly (env is pre-activated), `ruff check .` and `mypy waper` before every commit. Google-style docstrings (`Args:`/`Returns:`) on every public function — the ruff `D` gate enforces it. Line length 100.
- Tests live in `tests/annotation/` (new) and `tests/interface/test_annotator.py`; data-loading tests are marked `@pytest.mark.slow`.

## Review Focus

1. **A packet straddling 0°/360° or the dateline**: centroid longitude and the Hovmöller line must be continuous, never jump 360°. Pinned in Task 1 (`test_centroid_across_greenwich`) and Task 6 (`test_centre_line_unwraps`).
2. **A crash or browser refresh mid-session, including mid-write**: reopening restores the last saved state; a truncated main file falls back to `.bak` with a warning. Pinned in Task 3 (`test_truncated_file_falls_back_to_bak`) and Task 8 (`test_reopen_restores_session`).
3. **A window that only partly crosses the seal date** (e.g. 2024-12-28 → 2025-01-07): sealed. Pinned in Task 4 (`test_window_crossing_seal_date_is_sealed`).
4. **A degenerate polygon from the draw tool** (fewer than 3 vertices, or a self-intersecting bow-tie): never saved invalid, never crashes the app; bow-ties are repaired with `shapely.make_valid`, fewer than 3 vertices are rejected with a message. Pinned in Task 8 (`test_degenerate_polygons`).
5. **Real dataset layouts**: `valid_time` instead of `time`, a singleton `pressure_level`, longitudes −180…180, descending latitudes, southern-hemisphere windows. Pinned in Task 4 (`test_load_field_normalises_layout`, `test_load_field_south`).

---

### Task 1: Label model

**Files:**
- Create: `waper/annotation/__init__.py` (empty docstring module), `waper/annotation/model.py`
- Test: `tests/annotation/__init__.py`, `tests/annotation/test_model.py`

**Interfaces:**
- Produces:
  - `Provenance = Literal["drawn", "seeded", "seeded_edited"]`, `FrameKind = Literal["keyframe", "interpolated"]`, `Geometry = shapely.Polygon | shapely.MultiPolygon`
  - `@dataclass Frame: time: pd.Timestamp; geometry: Geometry; kind: FrameKind = "keyframe"; provenance: Provenance = "drawn"; seed_iou: float | None = None`
  - `@dataclass PacketTrack: packet_id: str; colour: str; keyframes: dict[pd.Timestamp, Frame]` with `def times(self) -> list[pd.Timestamp]` (sorted keyframe times)
  - `@dataclass Event: kind: Literal["merge", "split"]; time: pd.Timestamp; parents: list[str]; children: list[str]` — merge has ≥2 parents and 1 child; split has 1 parent and ≥2 children; `__post_init__` raises `ValueError` otherwise.
  - `def centroid_lonlat(geometry: Geometry, hemisphere: str) -> tuple[float, float]` — area-weighted centroid in stereo metres, inverse-projected to (lon in [0, 360), lat).
  - `def seed_iou(seed: Geometry, final: Geometry) -> float` — intersection area / union area.

- [ ] **Step 1: Write the failing tests**

```python
def test_centroid_of_symmetric_cap_is_its_centre():
    # a disc of radius 1000 km around (lon=90, lat=50), built in stereo coords
    lon, lat = centroid_lonlat(_disc(90, 50, 1000e3, "north"), "north")
    assert lon == pytest.approx(90, abs=0.5) and lat == pytest.approx(50, abs=0.5)

def test_centroid_across_greenwich():
    lon, _ = centroid_lonlat(_disc(0, 50, 1500e3, "north"), "north")
    assert min(lon, 360 - lon) < 0.5          # near 0°, never ~180°

def test_centroid_south():
    lon, lat = centroid_lonlat(_disc(200, -45, 1000e3, "south"), "south")
    assert lat == pytest.approx(-45, abs=0.5) and lon == pytest.approx(200, abs=0.5)

def test_multipolygon_centroid_is_area_weighted():
    big, small = _disc(60, 40, 1500e3, "north"), _disc(120, 65, 300e3, "north")
    lon, _ = centroid_lonlat(shapely.MultiPolygon([big, small]), "north")
    assert 60 < lon < 75

def test_seed_iou_identity_and_disjoint():
    d = _disc(90, 50, 1000e3, "north")
    assert seed_iou(d, d) == pytest.approx(1.0)
    assert seed_iou(d, _disc(270, 50, 1000e3, "north")) == 0.0

def test_event_validation():
    t = pd.Timestamp("2024-01-05T06")
    Event("merge", t, ["P1", "P2"], ["P1"])
    with pytest.raises(ValueError):
        Event("merge", t, ["P1"], ["P2"])
    with pytest.raises(ValueError):
        Event("split", t, ["P1"], ["P2"])
```

`_disc(lon, lat, radius_m, hemisphere)` is a test helper: project the point with `polygon_crs(hemisphere)` and `.buffer(radius_m)`.

- [ ] **Step 2: Run** `pytest tests/annotation/test_model.py -v` — expect FAIL (`ModuleNotFoundError: waper.annotation`).
- [ ] **Step 3: Implement `waper/annotation/model.py`** with the interfaces above. Inverse-project with `PLATE_CARREE.transform_point(x, y, polygon_crs(hemisphere))`, then `% 360`.
- [ ] **Step 4: Run** `pytest tests/annotation/test_model.py -v` — expect PASS. Then `ruff check . && mypy waper`.
- [ ] **Step 5: Commit** `feat(annotation): label model — frames, packet tracks, events, centroids`

---

### Task 2: Keyframe interpolation

**Files:**
- Create: `waper/annotation/interpolate.py`
- Test: `tests/annotation/test_interpolate.py`

**Interfaces:**
- Consumes: `Frame`, `PacketTrack`, `Geometry` (Task 1).
- Produces:
  - `class TopologyMismatchError(ValueError)` — message names the packet and both keyframe times.
  - `def resample_ring(polygon: shapely.Polygon, n: int = 128) -> np.ndarray` — `(n, 2)` exterior points, equal arc-length spacing, counter-clockwise, starting at the point nearest the ray from the centroid towards +y.
  - `def interpolate_geometry(a: Geometry, b: Geometry, frac: float, n: int = 128) -> Geometry` — `frac` in [0, 1]; parts of MultiPolygons are paired by `scipy.optimize.linear_sum_assignment` on centroid distance; unequal part counts raise `TopologyMismatchError`. Holes are dropped (exterior only).
  - `def fill_track(track: PacketTrack, times: Sequence[pd.Timestamp]) -> list[Frame]` — one `Frame` per element of `times` lying within `[first keyframe, last keyframe]`: keyframes returned as-is, others `kind="interpolated"`, `provenance` taken from the earlier keyframe, `seed_iou=None`.

- [ ] **Step 1: Write the failing tests**

```python
def test_identical_keyframes_interpolate_to_themselves():
    sq = shapely.box(0, 0, 1e6, 1e6)
    mid = interpolate_geometry(sq, sq, 0.5)
    assert mid.symmetric_difference(sq).area / sq.area < 1e-3

def test_translation_halfway():
    a = shapely.box(0, 0, 1e6, 1e6)
    b = shapely.affinity.translate(a, xoff=2e6)
    mid = interpolate_geometry(a, b, 0.5)
    assert mid.centroid.x == pytest.approx(1.5e6, rel=1e-3)
    assert mid.area == pytest.approx(a.area, rel=1e-2)

def test_growing_disc_area_is_between():
    a, b = shapely.Point(0, 0).buffer(1e6), shapely.Point(0, 0).buffer(2e6)
    assert a.area < interpolate_geometry(a, b, 0.5).area < b.area

def test_endpoints_are_exact():
    a, b = shapely.box(0, 0, 1e6, 1e6), shapely.Point(5e6, 0).buffer(1e6)
    assert interpolate_geometry(a, b, 0.0).symmetric_difference(a).area / a.area < 1e-2
    assert interpolate_geometry(a, b, 1.0).symmetric_difference(b).area / b.area < 1e-2

def test_multipolygon_parts_pair_by_position():
    a = shapely.MultiPolygon([shapely.box(0, 0, 1e6, 1e6), shapely.box(5e6, 0, 6e6, 1e6)])
    b = shapely.MultiPolygon([shapely.box(6e6, 0, 7e6, 1e6), shapely.box(1e6, 0, 2e6, 1e6)])
    mid = interpolate_geometry(a, b, 0.5)
    xs = sorted(p.centroid.x for p in mid.geoms)
    assert xs == pytest.approx([1e6, 6e6], rel=1e-2)

def test_part_count_mismatch_raises():
    a = shapely.MultiPolygon([shapely.box(0, 0, 1, 1), shapely.box(3, 0, 4, 1)])
    with pytest.raises(TopologyMismatchError):
        interpolate_geometry(a, shapely.box(0, 0, 1, 1), 0.5)

def test_fill_track_marks_kinds_and_bounds():
    # keyframes at 00Z and 12Z, cadence 6 h, times 18Z the day before .. 18Z
    frames = fill_track(track, times)
    assert [f.kind for f in frames] == ["keyframe", "interpolated", "keyframe"]
```

- [ ] **Step 2: Run** `pytest tests/annotation/test_interpolate.py -v` — expect FAIL.
- [ ] **Step 3: Implement `waper/annotation/interpolate.py`.** Blend point arrays linearly (`(1-frac)*ra + frac*rb`) and rebuild with `shapely.Polygon`, then `shapely.make_valid` if the result is invalid.
- [ ] **Step 4: Run** the tests — expect PASS. `ruff check . && mypy waper`.
- [ ] **Step 5: Commit** `feat(annotation): keyframe polygon interpolation`

---

### Task 3: JSONL store

**Files:**
- Create: `waper/annotation/store.py`
- Test: `tests/annotation/test_store.py`

**Interfaces:**
- Consumes: `PacketTrack`, `Frame`, `Event`, `centroid_lonlat` (Task 1); `fill_track` (Task 2).
- Produces:
  - `SCHEMA_VERSION = 1`; `ROLES = ("gold", "seeded", "llm", "audit", "adjudicated")`; `KINDS = ("packet_track", "event", "llm_trace", "audit", "audit_sample", "adjudication")`
  - `class SchemaError(ValueError)`
  - `def label_path(root: Path, window_id: str, role: str) -> Path` → `root / f"{window_id}.{role}.jsonl"`; unknown role raises `ValueError`.
  - `def validate_record(record: dict) -> None` — raises `SchemaError` naming the missing/invalid field.
  - `def write_records(path: Path, records: Sequence[dict]) -> None` — validate all first; write `path.with_suffix(".jsonl.tmp")`; if `path` exists copy it to `path.with_name(path.name + ".bak")`; `os.replace` the tmp over `path`.
  - `def read_records(path: Path) -> list[dict]` — missing file → `[]`; any unparseable line → `warnings.warn` and read the `.bak`; both unreadable → raise `SchemaError`.
  - `def track_to_record(track: PacketTrack, times: Sequence[pd.Timestamp], hemisphere: str, header: dict) -> dict` and `def record_to_track(record: dict) -> PacketTrack` (rebuilds from frames with `kind == "keyframe"`).
  - `def event_to_record(event: Event, header: dict) -> dict` and `def record_to_event(record: dict) -> Event`.
- Record fields (every record): `schema_version`, `kind`, `dataset`, `window_id`, `annotator` (`"joy"` or `"<model id>/pass<n>"`), `render_hash`, `prompt_hash` (null for humans), `status` (`draft` | `accepted` | `disputed` | `adjudicated`), `created`, `modified` (ISO-8601 UTC).
  - `packet_track`: `packet_id`, `colour`, `hemisphere`, `crs` (`"stere_north"`/`"stere_south"`), `frames: [{time, kind, provenance, seed_iou, geometry_wkb_hex, centroid_lon, centroid_lat}]` — all frames from `fill_track`.
  - `event`: `event_kind`, `time`, `parents`, `children`.
  - `llm_trace`: `label_id`, `pass`, `start: {lon, time}`, `end: {lon, time}`, `confidence` (0–1), `conflict_id` (null unless `status == "disputed"`).
  - `audit_sample`: `seed`, `fraction`, `label_ids`. `audit`: `label_id`, `verdict` (`correct` | `wrong` | `partly`), `correction_packet_id` (nullable). `adjudication`: `conflict_id`, `choice` (a `label_id`, `"none"`, or `"own:<packet_id>"`).

- [ ] **Step 1: Write the failing tests**

```python
def test_track_round_trip(tmp_path):            # PacketTrack → record → file → record → PacketTrack
    ...; assert back.keyframes.keys() == track.keyframes.keys()
    assert back.keyframes[t0].geometry.equals_exact(track.keyframes[t0].geometry, 1e-6)

def test_record_carries_interpolated_frames_and_centroids(): ...  # 3 frames, middle "interpolated"

def test_missing_field_rejected_and_nothing_written(tmp_path):
    with pytest.raises(SchemaError, match="annotator"):
        write_records(p, [rec_without_annotator])
    assert not p.exists()

def test_second_write_keeps_bak(tmp_path):
    write_records(p, [r1]); write_records(p, [r2])
    assert read_records(p) == [r2]
    assert read_records(p.with_name(p.name + ".bak")) == [r1]

def test_truncated_file_falls_back_to_bak(tmp_path):
    write_records(p, [r1]); write_records(p, [r1, r2])
    p.write_text(p.read_text()[:-20])                 # simulate a torn write
    with pytest.warns(UserWarning, match="bak"):
        assert read_records(p) == [r1]

def test_label_path_rejects_unknown_role(tmp_path):
    with pytest.raises(ValueError): label_path(tmp_path, "w1", "final")
```

- [ ] **Step 2: Run** `pytest tests/annotation/test_store.py -v` — expect FAIL.
- [ ] **Step 3: Implement `waper/annotation/store.py`.** Geometry as `shapely.to_wkb(g, hex=True)`; times as ISO strings.
- [ ] **Step 4: Run** the tests — expect PASS. `ruff check . && mypy waper`.
- [ ] **Step 5: Commit** `feat(annotation): versioned JSONL label store with atomic writes`

---

### Task 4: Window registry, holdout lock, field loader

**Files:**
- Create: `waper/annotation/windows.py`, `benchmarks/annotations/windows.yaml`, `benchmarks/annotations/README.md`
- Test: `tests/annotation/test_windows.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Window: id: str; dataset: str; variable: str; start: pd.Timestamp; end: pd.Timestamp; hemisphere: Literal["north", "south"]; split: Literal["dev", "holdout"]; role: Literal["gold", "seeded", "audit"]; cadence_hours: int = 6; coarsen: int = 1` with `def times(self) -> pd.DatetimeIndex` (start..end inclusive at the cadence).
  - `SEAL_DATE = pd.Timestamp("2025-01-01")`
  - `def load_registry(path: Path) -> dict[str, Window]` — YAML mapping `windows: [ {id, dataset, ...}, ... ]`; duplicate ids raise `ValueError`.
  - `def sealed_reasons(window: Window) -> list[str]` — empty list means open. Rules: `split == "holdout"`; `window.end >= SEAL_DATE`; basename `validation.nc` and `hemisphere == "south"`; basename `validation.nc`, north, any overlap with 2024-03-01…2024-03-31T23; basename `event_winds_abs_1.nc`.
  - `class SealedWindowError(RuntimeError)`
  - `@dataclass(frozen=True) OpenWindow: window: Window; unlocked: bool` — only `open_window` constructs it.
  - `def open_window(window: Window, *, unlock_log: Path, unlock_holdout: str | None = None) -> OpenWindow` — sealed and no reason → raise `SealedWindowError` listing the reasons; sealed with reason → append `{time, window_id, reason, sealed_reasons}` to `unlock_log` and return `unlocked=True`; empty-string reason counts as none.
  - `def load_field(ow: OpenWindow) -> xr.DataArray` — dims exactly `("time", "latitude", "longitude")`: rename `valid_time`→`time`; squeeze/drop `pressure_level`; `longitude % 360` then sort; latitude ascending; restrict to the window's hemisphere (lat ≥ 0 north, ≤ 0 south); select `window.times()`; block-mean by `coarsen` (`.coarsen(latitude=c, longitude=c, boundary="trim").mean()`) when `coarsen > 1`. Missing times raise `KeyError` naming them.
- `windows.yaml` ships with one entry only, a development example: `id: apr2011-dev-example`, `dataset: datasets/forecast_bust_hourly.nc`, `variable: v`, 2011-04-08 → 2011-04-18, north, `split: dev`, `role: seeded`, `coarsen: 4`. Do **not** add gold windows: Joy picks those (spec §7). The README states the file naming, roles and the seal rules in five lines.

- [ ] **Step 1: Write the failing tests**

```python
def test_dev_window_opens(tmp_path): assert open_window(dev, unlock_log=log).unlocked is False

def test_holdout_split_is_sealed(tmp_path):
    with pytest.raises(SealedWindowError, match="holdout"): open_window(holdout, unlock_log=log)

def test_window_crossing_seal_date_is_sealed():
    w = replace(dev, start=pd.Timestamp("2024-12-28"), end=pd.Timestamp("2025-01-07"))
    assert any("2025-01-01" in r for r in sealed_reasons(w))

@pytest.mark.parametrize("dataset,hemi,start,end", [
    ("datasets/validation.nc", "south", "2024-01-05", "2024-01-15"),
    ("datasets/validation.nc", "north", "2024-02-25", "2024-03-02"),
    ("datasets/event_winds_abs_1.nc", "north", "2011-04-01", "2011-04-10"),
])
def test_named_sealed_datasets(dataset, hemi, start, end): assert sealed_reasons(...) != []

def test_validation_nh_february_is_open(): assert sealed_reasons(feb_nh) == []

def test_unlock_requires_reason_and_logs(tmp_path):
    with pytest.raises(SealedWindowError): open_window(holdout, unlock_log=log, unlock_holdout="")
    ow = open_window(holdout, unlock_log=log, unlock_holdout="Gate G4 gold labelling")
    assert ow.unlocked and json.loads(log.read_text().splitlines()[-1])["reason"] == "Gate G4 gold labelling"

def test_load_field_normalises_layout(tmp_path):
    # write a tiny nc: dims (valid_time, pressure_level=1, latitude desc 90..-90, longitude -180..179), hourly
    da = load_field(open_window(w, unlock_log=log))
    assert da.dims == ("time", "latitude", "longitude")
    assert da.longitude.min() >= 0 and da.longitude.max() < 360 and bool((da.longitude.diff("longitude") > 0).all())
    assert bool((da.latitude.diff("latitude") > 0).all()) and float(da.latitude.min()) >= 0
    assert len(da.time) == len(w.times())           # 6-hourly subset of hourly data

def test_load_field_south(tmp_path): assert float(da.latitude.max()) <= 0

def test_registry_ships_example_and_no_gold():
    reg = load_registry(Path("benchmarks/annotations/windows.yaml"))
    assert "apr2011-dev-example" in reg and all(w.role != "gold" for w in reg.values())
```

- [ ] **Step 2: Run** `pytest tests/annotation/test_windows.py -v` — expect FAIL.
- [ ] **Step 3: Implement `waper/annotation/windows.py`**, `windows.yaml`, README.
- [ ] **Step 4: Run** the tests — expect PASS. `ruff check . && mypy waper`.
- [ ] **Step 5: Commit** `feat(annotation): window registry, holdout lock and field loader`

---

### Task 5: Reproducible audit sample

**Files:**
- Create: `waper/annotation/sampling.py`
- Test: `tests/annotation/test_sampling.py`

**Interfaces:**
- Consumes: `read_records`, `write_records`, `label_path` (Task 3).
- Produces:
  - `def draw_audit_sample(label_ids: Sequence[str], seed: int, fraction: float = 0.15) -> list[str]` — sorts the ids first, then `numpy.random.default_rng(seed).choice(..., size=ceil(fraction * n), replace=False)`; returns sorted; `n == 0` → `[]`.
  - `def start_audit(root: Path, window_id: str, header: dict, seed: int, fraction: float = 0.15) -> list[str]` — reads `llm` labels with `status == "accepted"`; if the `audit` file already holds an `audit_sample` record, returns its `label_ids` unchanged (ignoring `seed`); otherwise draws, writes the `audit_sample` record (plus any existing audit records), and returns it.

- [ ] **Step 1: Write the failing tests**

```python
def test_sample_size_and_determinism():
    ids = [f"L{i}" for i in range(40)]
    s = draw_audit_sample(ids, seed=7)
    assert len(s) == 6 and s == draw_audit_sample(list(reversed(ids)), seed=7)

def test_empty(): assert draw_audit_sample([], seed=1) == []

def test_sample_written_before_use_and_never_redrawn(tmp_path):
    first = start_audit(tmp_path, "w1", header, seed=1)
    assert read_records(label_path(tmp_path, "w1", "audit"))[0]["kind"] == "audit_sample"
    assert start_audit(tmp_path, "w1", header, seed=999) == first

def test_only_accepted_labels_are_sampled(tmp_path): ...   # disputed ids never appear
```

- [ ] **Step 2: Run** — expect FAIL. **Step 3:** implement. **Step 4:** run — expect PASS; `ruff check . && mypy waper`.
- [ ] **Step 5: Commit** `feat(annotation): reproducible audit sample`

---

### Task 6: Hovmöller

**Files:**
- Create: `waper/annotation/hovmoller.py`
- Test: `tests/annotation/test_hovmoller.py`

**Interfaces:**
- Consumes: `PacketTrack`, `centroid_lonlat` (Task 1); `fill_track` (Task 2).
- Produces:
  - `def band_mean(field: xr.DataArray, lat_band: tuple[float, float] = (30.0, 70.0)) -> xr.DataArray` — dims `("time", "longitude")`; `lat_band` is in positive degrees and is mirrored to negative latitudes when the field's latitudes are ≤ 0; cos-latitude weighted.
  - `def centre_lines(tracks: Mapping[str, PacketTrack], times: Sequence[pd.Timestamp], hemisphere: str) -> dict[str, pd.DataFrame]` — columns `time`, `lon` (unwrapped with `np.unwrap` in degrees, so continuous and possibly outside [0, 360)), `lat`.
  - `def split_at_wrap(line: pd.DataFrame) -> list[pd.DataFrame]` — re-wraps `lon` to [0, 360) and splits wherever consecutive points differ by more than 180°, so no plotted segment spans the map.
  - `def hovmoller_plot(band: xr.DataArray, lines: Mapping[str, pd.DataFrame], colours: Mapping[str, str], current_time: pd.Timestamp | None = None) -> hv.Overlay` — `hv.QuadMesh` (diverging cmap, symmetric limits), one `hv.Path` per wrapped segment, an `hv.HLine` at `current_time`. Axes: **x = longitude, y = time**, so a `Tap` gives `(lon, time)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_band_mean_weights_by_cos_lat(): ...   # field = lat, band (30,70) → cos-weighted mean ≈ 48.3

def test_band_mean_south_mirrors_band(): ...   # SH field: only lats in [-70,-30] contribute

def test_centre_line_unwraps():
    # a packet moving 350° → 10° over 2 frames
    line = centre_lines({"P1": track}, times, "north")["P1"]
    assert line["lon"].diff().dropna().abs().max() < 30

def test_split_at_wrap_breaks_segments():
    segs = split_at_wrap(pd.DataFrame({"time": t3, "lon": [350, 365, 380], "lat": [50] * 3}))
    assert len(segs) == 2 and all(s["lon"].between(0, 360).all() for s in segs)

def test_hovmoller_plot_renders():
    hv.extension("bokeh"); hv.render(hovmoller_plot(band, lines, {"P1": "#c0392b"}, times[1]))
```

- [ ] **Step 2: Run** — expect FAIL. **Step 3:** implement. **Step 4:** run — expect PASS; `ruff check . && mypy waper`.
- [ ] **Step 5: Commit** `feat(annotation): band-mean Hovmöller with wrap-safe centre lines`

---

### Task 7: Seeds from identification

**Files:**
- Create: `waper/annotation/seeds.py`
- Test: `tests/annotation/test_seeds.py`

**Interfaces:**
- Consumes: `OpenWindow`, `sealed_reasons`, `load_field` (Task 4); `waper.interface.api.Waper`, `WaperConfig`; `waper.io.extract.extract_rwps`; `waper.io.write_meta`, `read_meta`.
- Produces:
  - `class SeedsNotAllowedError(RuntimeError)`
  - `def config_hash(config: WaperConfig) -> str` — first 12 hex chars of SHA-256 of `config.to_yaml()`.
  - `def seed_cache_dir(cache_root: Path, window_id: str, config: WaperConfig) -> Path` → `cache_root / f"{window_id}-{config_hash(config)}"`.
  - `def compute_seeds(ow: OpenWindow, config: WaperConfig, cache_root: Path, n_jobs: int = 1) -> Path` — raises `SeedsNotAllowedError` if `window.role == "gold"` or `sealed_reasons(window)` is non-empty (even when unlocked). Otherwise, if the cache dir has `rwps.parquet` and `meta.json`, return it; else build `Waper.from_config(field.to_dataset(name=config.scalar_name), dataclasses.replace(config, time_label="time", latitude_label="latitude", longitude_label="longitude", hemisphere=window.hemisphere))`, run `identify_rwps(n_jobs)` only (no tracking), write `extract_rwps(w)` to `rwps.parquet` and `meta.json` with `time0` (ISO), `dt_hours`, `hemisphere`, `config_hash`, `window_id`.
  - `def seed_polygons(seed_dir: Path, time: pd.Timestamp) -> list[Geometry]` — rows of `rwps.parquet` whose index matches `(time - time0) / dt_hours`; geometries from `geometry_wkb`; a time off the cadence raises `KeyError`.
  - Cache dir root default: `benchmarks/annotations/seeds/` (git-ignored — add the line to `.gitignore`).

- [ ] **Step 1: Write the failing tests**

```python
def test_gold_window_refuses_seeds(tmp_path):
    with pytest.raises(SeedsNotAllowedError, match="gold"): compute_seeds(open_gold, cfg, tmp_path)

def test_unlocked_sealed_window_refuses_seeds(tmp_path):
    with pytest.raises(SeedsNotAllowedError, match="sealed"): compute_seeds(unlocked_holdout, cfg, tmp_path)

def test_config_hash_changes_with_config():
    assert config_hash(cfg) != config_hash(replace(cfg, clip_value=3))

def test_seeds_from_synthetic_field(tmp_path, two_timestep_field):
    # write two_timestep_field as a tiny nc with real times, window over it, role "seeded"
    d = compute_seeds(ow, cfg, tmp_path)
    polys = seed_polygons(d, ow.window.start)
    assert len(polys) >= 1 and all(p.is_valid for p in polys)
    assert compute_seeds(ow, cfg, tmp_path) == d          # cached, no recompute (patch Waper to assert)

@pytest.mark.slow
def test_seeds_april_2011_two_frames(tmp_path): ...  # forecast_bust_hourly.nc, coarsen 4, operating-point YAML
```

`cfg` is `WaperConfig.from_yaml("datasets/configs/visualize_operating_point.yaml")`.

- [ ] **Step 2: Run** `pytest tests/annotation/test_seeds.py -v -m "not slow"` — expect FAIL.
- [ ] **Step 3:** implement. **Step 4:** run with and without `-m slow` — expect PASS; `ruff check . && mypy waper`.
- [ ] **Step 5: Commit** `feat(annotation): identification seeds, cached per window and config`

---

### Task 8: Annotation session (the editing core)

**Files:**
- Create: `waper/annotation/session.py`
- Test: `tests/annotation/test_session.py`

**Interfaces:**
- Consumes: Tasks 1–7.
- Produces `class AnnotationSession`:
  - `@classmethod open(cls, ow: OpenWindow, root: Path, annotator: str = "joy", seed_dir: Path | None = None) -> AnnotationSession` — the window's role picks the mode: `gold` and `seeded` are **draw** mode (tracks + events saved to the `gold` / `seeded` file); `audit` is **audit + adjudicate** mode (audit records to the `audit` file; packet tracks drawn as corrections or own answers, plus adjudication records, to the `adjudicated` file). Loads existing records from those files and restores the state. `seed_dir` must be `None` for gold or sealed windows (else `SeedsNotAllowedError`).
  - Properties: `times: pd.DatetimeIndex`, `hemisphere`, `tracks: dict[str, PacketTrack]`, `events: list[Event]`, `seeds_allowed: bool`.
  - `new_packet(self) -> str` — ids `P1, P2, …`; colour from a fixed 12-colour cycle.
  - `set_polygon(self, packet_id: str, time: pd.Timestamp, geometry: Geometry, seed: Geometry | None = None) -> Frame` — `time` must be in `times` (else `ValueError`); geometry with < 3 distinct vertices → `ValueError("polygon needs at least 3 vertices")`; invalid → `shapely.make_valid`, keeping only polygonal parts; provenance `drawn` if `seed is None`, else `seeded` if IoU ≥ 0.99 else `seeded_edited`, with `seed_iou`. Always creates/replaces a **keyframe** (editing an interpolated frame promotes it). Autosaves.
  - `delete_frame(self, packet_id, time) -> None`, `delete_packet(self, packet_id) -> None` (also removes its events).
  - `link(self, kind: Literal["merge", "split"], time, parents: list[str], children: list[str]) -> Event` — autosaves.
  - `frames_at(self, time) -> dict[str, Frame]` — via `fill_track`; a packet whose interpolation raises `TopologyMismatchError` is reported in `self.problems: list[str]` and skipped, never raised.
  - `undo(self) -> bool`, `redo(self) -> bool` — snapshot stack (deep copy of tracks + events) per mutating call; autosave after each.
  - `record_audit(self, label_id: str, verdict: Literal["correct", "wrong", "partly"], correction_packet_id: str | None = None) -> None` — `label_id` must be in the audit sample (`start_audit`) else `ValueError`.
  - `disputes(self) -> dict[str, list[dict]]` — `llm_trace` records with `status == "disputed"` grouped by `conflict_id`.
  - `adjudicate(self, conflict_id: str, choice: str) -> None` — `choice` is one of that conflict's `label_id`s, `"none"`, or `"own:<packet_id>"` of an existing packet; writes to the `adjudicated` file with `status: "adjudicated"`.
  - `save(self) -> None` — writes the role file via `write_records` (tracks + events, or audit records); called by every mutator.

- [ ] **Step 1: Write the failing tests**

```python
def test_draw_two_keyframes_and_interpolate(session):
    p = session.new_packet()
    session.set_polygon(p, t[0], disc_a); session.set_polygon(p, t[2], disc_b)
    assert session.frames_at(t[1])[p].kind == "interpolated"

def test_editing_interpolated_frame_promotes_it(session): ...

def test_seed_provenance(session):
    assert session.set_polygon(p, t[0], seed, seed=seed).provenance == "seeded"
    f = session.set_polygon(p, t[0], scaled(seed, 1.3), seed=seed)
    assert f.provenance == "seeded_edited" and 0 < f.seed_iou < 0.99

def test_degenerate_polygons(session):
    with pytest.raises(ValueError, match="3 vertices"):
        session.set_polygon(p, t[0], shapely.Polygon([(0, 0), (1e6, 0), (0, 0)]))
    bowtie = shapely.Polygon([(0, 0), (1e6, 1e6), (1e6, 0), (0, 1e6)])
    assert session.set_polygon(p, t[0], bowtie).geometry.is_valid

def test_time_off_cadence_rejected(session): ...

def test_gold_session_refuses_seed_dir(tmp_path): ...  # SeedsNotAllowedError

def test_reopen_restores_session(tmp_path):
    s = AnnotationSession.open(ow, tmp_path); p = s.new_packet(); s.set_polygon(p, t[0], disc_a)
    s.link("split", t[0], [p], [s.new_packet(), s.new_packet()])  # links are by id only
    s2 = AnnotationSession.open(ow, tmp_path)
    assert s2.tracks.keys() == s.tracks.keys() and len(s2.events) == 1

def test_undo_redo(session): ...       # undo removes last keyframe; redo restores; file follows

def test_topology_mismatch_is_reported_not_raised(session): ...

def test_audit_only_sampled_labels(tmp_path): ...
def test_adjudicate_choices(tmp_path): ...  # valid label id, "none", "own:P1"; unknown → ValueError
```

- [ ] **Step 2: Run** `pytest tests/annotation/test_session.py -v` — expect FAIL.
- [ ] **Step 3:** implement. Undo snapshots with `copy.deepcopy`; shapely geometries are immutable so this is cheap.
- [ ] **Step 4:** run — expect PASS; full `pytest -m "not slow"`; `ruff check . && mypy waper`.
- [ ] **Step 5: Commit** `feat(annotation): editing session with autosave, undo and audit/adjudication records`

---

### Task 9: Panel screen (layout A) and CLI

**Files:**
- Create: `waper/interface/annotator.py`
- Test: `tests/interface/test_annotator.py`

**Interfaces:**
- Consumes: `AnnotationSession` (Task 8), `load_field` (Task 4), `band_mean`, `centre_lines`, `hovmoller_plot` (Task 6), `seed_polygons` (Task 7), `default_projection`, `polygon_crs` (`waper.interface.projections`).
- Produces:
  - `class Annotator(param.Parameterized)` with `time_index = param.Integer`, `active_packet = param.String`, `show_seeds = param.Boolean` (forced `False` and its widget disabled when `not session.seeds_allowed`), `lat_band = param.Range(default=(30, 70))`, `projection_name = param.Selector(["polar", "india_ortho"])`; `def __init__(self, session: AnnotationSession, field: xr.DataArray, seed_dir: Path | None = None)`; `def panel(self) -> pn.viewable.Viewable`; `def _on_draw(self, data: dict) -> None` (the `PolyDraw`/`PolyEdit` stream callback: converts the active packet's drawn `xs/ys` — display-CRS coordinates — to stereo metres with `polygon_crs(hemisphere)` and calls `session.set_polygon`; `ValueError` messages go to a `pn.pane.Alert`, never raised).
  - Layout A: left sidebar (window id, split, role, mode; packet list with colour swatch, keyframe count and links; buttons New / Delete / Merge / Split / Undo / Redo; audit verdict buttons in audit mode; dispute list in adjudicate mode; lat-band slider; `session.problems` shown as warnings), main column = map (`gv.Image` of `field` at the current time, diverging cmap, coastlines; each packet's frame polygon from `frames_at` in its colour, keyframes solid, interpolated dashed; seeds as grey outlines only if `show_seeds`) over the time slider (`pn.widgets.DiscreteSlider` with keyframe ticks in its label) over the Hovmöller strip (`hovmoller_plot`, `hv.streams.Tap` → nearest time index).
  - `def annotate(window_id: str, *, registry: Path = Path("benchmarks/annotations/windows.yaml"), root: Path = Path("benchmarks/annotations"), unlock_holdout: str | None = None, seed_config: Path | None = Path("datasets/configs/visualize_operating_point.yaml")) -> pn.viewable.Viewable` — opens the window (holdout lock applies), loads the field, computes seeds only when allowed, opens the session.
  - `python -m waper.interface.annotator --window ID [--unlock-holdout REASON] [--port N]` → `pn.serve(annotate(...), show=True)`.

- [ ] **Step 1: Write the failing tests** (synthetic window from `two_timestep_field` with real timestamps; no server)

```python
def test_panel_builds(annotator): hv.extension("bokeh"); annotator.panel()   # renders without error

def test_draw_callback_sets_keyframe(annotator):
    annotator._on_draw({"xs": [xs_display], "ys": [ys_display]})
    assert annotator.session.tracks[annotator.active_packet].keyframes

def test_draw_callback_degenerate_shows_alert(annotator):
    annotator._on_draw({"xs": [[0, 1]], "ys": [[0, 1]]})
    assert "3 vertices" in annotator._alert.object

def test_gold_hides_seeds(gold_annotator):
    assert gold_annotator.show_seeds is False and gold_annotator._seed_toggle.disabled

def test_hovmoller_tap_jumps_time(annotator):
    annotator._on_tap(x=100.0, y=times[1]); assert annotator.time_index == 1

def test_annotate_refuses_sealed_without_reason(tmp_path): ...   # SealedWindowError
```

- [ ] **Step 2: Run** `pytest tests/interface/test_annotator.py -v` — expect FAIL.
- [ ] **Step 3:** implement.
- [ ] **Step 4:** run — expect PASS; full `pytest -m "not slow"`; `ruff check . && mypy waper`.
- [ ] **Step 5: Commit** `feat(interface): Panel annotator — map drawing, time slider, Hovmöller strip`

---

### Task 10: Hands-on check on April 2011, and docs

**Files:**
- Modify: `benchmarks/annotations/README.md` (how to launch, keyboard-free workflow in 8 lines), `README.md` of the repo only if it lists entry points.

- [ ] **Step 1:** `python -m waper.interface.annotator --window apr2011-dev-example` — the browser opens; seeds compute once (first run is slow; second run is instant from cache).
- [ ] **Step 2:** In the browser: create a packet, accept a seed at one time, draw a freehand polygon 24 h later, scrub to the frame between and see the dashed interpolated outline, see the line on the Hovmöller, undo once, refresh the page and confirm the state is restored from `benchmarks/annotations/apr2011-dev-example.seeded.jsonl`.
- [ ] **Step 3:** Delete that test label file. Record in the README anything about Bokeh drawing that was clumsy (this is the evidence for or against the OpenLayers fallback of spec §5).
- [ ] **Step 4:** Full verification: `pytest -m "not slow"`, `pytest -m slow tests/annotation`, `ruff check .`, `mypy waper` — all clean.
- [ ] **Step 5: Commit** `docs(annotation): launch and workflow notes`. Then ask Joy to try a labelling session and to pick the four gold windows (spec §7).
