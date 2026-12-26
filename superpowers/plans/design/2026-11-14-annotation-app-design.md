# Packet Annotation App — Design

> **Date:** 2026-11-14. **Status:** design, pending Joy's approval.
> **Context:** decision 4 of `tracking_reset_plan.md` §9. Joy accepted the gold labels and the
> 15% audit of §5.4 on the condition that labelling is done in a Panel app built into `waper`
> and reusable on any dataset.
> Items marked *(builder's call / Claude's call)* were not discussed with Joy and may be changed.

## 1. Intent

Joy has to produce the human ground truth for the L3 layer of the tracking benchmark:
- hand-label four 10-day windows, two in the development split and two in the holdout split;
- audit a random 15% of the labels the LLM annotator accepted;
- adjudicate the LLM passes that disagree.

Doing that from static figures is slow and error-prone. The app exists to make those hours
efficient and the labels trustworthy. It is built into `waper`, not as a one-off script, because
the same job will recur on every new dataset. That includes subtropical and Western Disturbance
work, where a longitude–time Hovmöller is not enough and packets have to be marked directly on
maps.

**What success looks like:** Joy labels a 10-day window in about 30 minutes. The labels load
directly into the §5.3 scoring as truth. Nothing about the labelling process biases the
benchmark toward either tracker.

## 2. Goals, non-goals, anti-goals

**Goals**
1. Draw packets as **polygons on maps**, keyed to a packet ID that persists across frames.
2. Make it cheap: polygons are drawn at **keyframes** and **interpolated** between them. Joy
   corrects only the frames where interpolation goes wrong.
3. Record **merges and splits** as links between packet IDs.
4. Cross-check identity on a **Hovmöller** that shows each packet's centre track as a line.
5. Three modes: **draw**, **audit** and **adjudicate** (§4).
6. **Seed polygons** from waper's existing identification, offered as editable outlines, in
   every mode except gold drawing.
7. Work on **any dataset** waper can identify: any `v` DataArray, either hemisphere.
8. Write every label to `benchmarks/annotations/*.jsonl` in a schema shared with the LLM
   annotator.

**Non-goals**
- The LLM annotator pipeline itself (plan Task 4.3) and the §5.3 scoring code. The app only
  writes the files those read.
- Repairing `RWPExplorer` (`waper/interface/explorer.py`). That is being handled separately;
  this app must not import from it or depend on it being fixed.
- A JavaScript drawing component (OpenLayers). This was considered and deferred (§5).
- Labelling trough and ridge axes or other internal anatomy. A packet is labelled as a whole.

**Anti-goals** (failure even if the app works)
- **Tracker output leaking into gold labels.** In gold-draw mode, no seed polygons, tracker
  tracks or envelope fields are shown. Only the plain `v` field is.
- **Opening sealed data by accident.** See the holdout lock in §4.5.
- **Losing work.** Two hours of labelling must not be lost to a browser refresh or a crash.

## 3. Constraints

- **Stack:** Panel 1.9 / HoloViews 1.22 / GeoViews / Bokeh 3.9, all already core dependencies
  in `pyproject.toml`. No new dependencies.
- **Coordinates:** polygons are stored in waper's native **polar-stereographic CRS** (metres,
  `+proj=stere +lat_0=±90`), the same CRS as `rwps.geometry_wkb` in the catalogue
  (`waper/io/extract.py:75`). This keeps dateline-straddling packets contiguous. Use
  `waper.interface.projections.polygon_crs(hemisphere)` for the CRS. A window lies in one
  hemisphere.
- **Display projection:** polar stereographic by default, configurable. Orthographic centred on
  India is needed for WD work; see `waper.interface.projections.default_projection`.
- **Seeds come from waper's identification** (`Waper.identify_rwps()`, per-timestep RWP
  polygons). The catalogue records time as an integer index with `dt_hours` in `meta`, not as
  dates, so the app must keep its own index→timestamp mapping (§4.4).
- **Holdout seal** (Joy, 2026-11-14): the following are sealed until Gate G4:
  - everything dated 2025-01-01 or later;
  - `validation.nc` NH for March 2024;
  - `validation.nc` SH;
  - `event_winds_abs_1.nc`.
- **Repo conventions:** test-first; `ruff check .` and `mypy waper` clean; run `pytest`
  directly; Google-style docstrings (`Args:` / `Returns:`), which the ruff `D` gate enforces.

## 4. Design

### 4.1 Layout (Joy chose layout A)

```
┌──────────────┬───────────────────────────────────────────────┐
│ Window/mode  │  MAP at t  (polar stereo | ortho)             │
│ dev · dates  │   v300 shading, packet polygons (one colour   │
│ mode: draw   │   per ID), seed outlines when allowed         │
│              │                                               │
│ Packets      ├───────────────────────────────────────────────┤
│ ● P1  ◆◆◆◆   │  ◀ ▶  time slider · ◆ keyframe ticks · 6 h    │
│ ● P2 →P1     ├───────────────────────────────────────────────┤
│ + new        │  HOVMÖLLER strip (lon →, time →): centre      │
│ Tools        │  lines per packet; click = jump to that time  │
│ draw edit    │                                               │
│ split merge  │                                               │
│ delete undo  │                                               │
└──────────────┴───────────────────────────────────────────────┘
```

The map gets most of the space. The Hovmöller is a strip under the time slider. It shows `v`
averaged over a latitude band set in the sidebar, defaulting to 30–70° in the window's
hemisphere *(Claude's call)*, with each packet's centroid longitude drawn as a line in its
colour. A kinked or broken line flags a wrong ID link.

### 4.2 The label model (`waper/annotation/model.py`)

- **PacketTrack:** `packet_id`, `colour`, and an ordered list of **frames**. Each frame has a
  timestamp, a polygon (stereo metres; a MultiPolygon is allowed for a packet that straddles
  two waveguides), its kind (`keyframe` or `interpolated`) and its provenance (`drawn`,
  `seeded`, or `seeded_edited`, with the IoU between the seed and the final polygon).
- **Events:** `merge` (parents → child, time) and `split` (parent → children, time), set from
  the packet list.
- **Derived centre track:** the area-weighted centroid of each frame's polygon, as lon/lat. This
  is what §5.3 scores and what LLM tracing labels are compared against.
- **Interpolation** (`waper/annotation/interpolate.py`): between two keyframes of the same
  packet, resample both outlines to the same number of vertices (by arc length, starting from
  the vertex nearest a fixed bearing from the centroid) and blend linearly in stereo
  coordinates. Interpolation only happens between keyframes with matching topology. If a
  MultiPolygon has a different number of parts at the two ends, Joy must add a keyframe. An
  edited interpolated frame becomes a keyframe. *(The exact resampling scheme is the builder's
  call; it must be unit-tested on shapes whose answer is known.)*
- **Frame cadence:** 6-hourly by default, configurable per window *(Claude's call: matches the
  plan's 6-hourly map strips, and gives 41 frames per 10-day window)*.

### 4.3 Modes

| Mode | Shown | Joy does | Output |
|---|---|---|---|
| **Draw (gold)** | `v` only. No seeds, no tracker output, no envelope | Draw, keyframe, link | `gold` labels |
| **Draw (seeded)** | `v` + seed outlines from identification | Accept, reshape, merge, split or delete seeds; draw new ones | labels with provenance; used for datasets beyond the benchmark |
| **Audit** | One LLM label at a time: its start→end line on the Hovmöller, a moving marker on the map, seeds available | Mark **correct / wrong / partly**, optionally draw a corrected polygon track | `audit` records |
| **Adjudicate** | All conflicting LLM passes for a window, one colour each | Pick a pass, reject all, or draw her own | `adjudicated` labels |

Gold-draw is a property of the window and is enforced by the app, not left to a checkbox. A
window registered as gold never shows seeds.

**Audit sampling:** 15% of accepted LLM labels, drawn with a seeded RNG. The seed and the
sampled label ids are written to the audit file before the first label is shown, so the sample
can be reproduced and cannot be re-drawn after viewing.

### 4.4 Windows and seeds

- **Window registry** `benchmarks/annotations/windows.yaml`. Each entry has: `id`, dataset path,
  variable, start, end, hemisphere, split (`dev` or `holdout`), role (`gold`, `seeded`, `audit`)
  and cadence. Window ids are stable keys in every label file.
- **Seeds:** on first open of a non-gold window, run `Waper.identify_rwps()` over the window's
  frames using a named `WaperConfig` YAML. Cache only the `rwps` table (`extract_rwps`) plus a
  `meta.json` with `time0`, `dt_hours`, `hemisphere` and the config hash, so frame index maps to
  timestamp. Later opens reuse the cache. *(Amended while planning: `save_catalogue` also
  extracts the tracking tables and so would require running the legacy tracker, which seeds do
  not need.)*

### 4.5 Holdout lock (`waper/annotation/windows.py`)

A window is **sealed** if:
- the registry says `split: holdout`, **or**
- any of its dates is on or after 2025-01-01, **or**
- it matches a sealed entry in a hard-coded list (`validation.nc` SH, March 2024 NH,
  `event_winds_abs_1.nc`).

Opening a sealed window raises an error unless the caller passes `unlock_holdout="<reason>"`.
The unlock is appended to `benchmarks/annotations/unlocks.jsonl` with time and reason. Sealed
windows never show seeds or tracker output, even after unlocking. The two holdout gold windows
are labelled last, just before Gate G4.

### 4.6 Storage (`waper/annotation/store.py`)

- One file per window and role: `benchmarks/annotations/<window_id>.<role>.jsonl`. Each line is
  a single packet track or event record. Every line carries: `dataset`, `window_id`, `annotator`
  (`joy` or `<model id>/pass<n>`), `render_hash` and `prompt_hash` (null for human labels),
  `status` (`draft`, `accepted`, `adjudicated`), `created`, `modified`.
- **Autosave** after every edit: write a temp file, then atomically rename it over the old one.
  Keep the previous version as `<file>.bak`. Reopening a window restores exactly where Joy left
  off.
- Undo/redo is an in-memory edit stack per session.
- The **JSONL schema is the contract** with the LLM annotator and the scorer. Define it once as
  a JSON-schema-like spec in `store.py`, validate on write, and version it (`schema_version`).

### 4.7 Code layout

| Path | Contents | Tested how |
|---|---|---|
| `waper/annotation/model.py` | PacketTrack, Frame, events, centroids | unit |
| `waper/annotation/interpolate.py` | keyframe interpolation | unit (known shapes) |
| `waper/annotation/store.py` | schema, JSONL read/write, autosave | unit, round-trip |
| `waper/annotation/windows.py` | registry, holdout lock, unlock log | unit |
| `waper/annotation/sampling.py` | reproducible audit sample | unit |
| `waper/annotation/hovmoller.py` | band-mean Hovmöller array + render. Shared with the LLM rendering of plan Task 4.2, so that task starts from here | unit |
| `waper/annotation/seeds.py` | run/cache identification for a window | `slow` test on a short April 2011 slice |
| `waper/interface/annotator.py` | Panel UI (layout A): GeoViews map with Bokeh `PolyDraw`/`PolyEdit` streams, time slider, Hovmöller with `Tap` stream, sidebar | smoke test: build the app object for a synthetic window without serving; callbacks driven programmatically |

Entry points: `waper.interface.annotator.annotate(window_id, ...)`, which returns a servable
Panel object for notebooks, and `python -m waper.interface.annotator --window <id>`, which calls
`panel serve`.

## 5. Approaches considered

1. **Panel + GeoViews with Bokeh's built-in polygon draw/edit tools (chosen by Joy).** Uses the
   existing stack and adds no dependencies. Draws directly in stereo CRS. Drawing is plain (no
   snapping; undo is our own).
2. **Panel + an OpenLayers JS component for the map.** Better drawing (snapping, vertex
   insertion, proper polar projections via proj4), but adds a JavaScript layer to maintain in a
   Python repo. Kept as the fallback: because all logic lives in `waper/annotation/`, only the
   map widget would change.
3. **Matplotlib `PolygonSelector`.** Dropped: laggy in a served app and awkward with many
   frames.

## 6. Decisions made with Joy (2026-11-14)

- The app is built into `waper` and reusable per dataset.
- Packets are marked **on maps**, because a Hovmöller is not sufficient. The Hovmöller stays as
  a cross-check.
- **Polygons** (option B), not boxes or points, because a packet may straddle two waveguides.
- Polygons are drawn at **keyframes** and interpolated, with merge/split links between IDs.
- **Seeds** come from waper's existing identification, **except in gold windows**, which Joy
  draws from scratch.
- The LLM keeps the plan's coarse **Hovmöller tracing and judging**. Joy's polygons reduce to
  centre tracks for comparison.
- Audit and adjudication modes as in §4.3.
- Layout **A**. Build approach **1**.

## 7. Left to the builder

- The exact polygon resampling and interpolation scheme (§4.2), within the stated constraints.
- Keyboard shortcuts, colours, widget details, and whether undo spans frames.
- How the Hovmöller band is picked for the SH or for WD windows, as long as it is a visible
  sidebar control.
- Choosing the four gold windows is **not** the builder's job. Claude proposes candidates from
  the dev and holdout split definitions (without opening holdout data), and Joy picks.
- Housekeeping: add `.superpowers/` to `.gitignore`.
