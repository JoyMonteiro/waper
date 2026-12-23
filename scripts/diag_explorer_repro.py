"""Reproduce the RWPExplorer end to end, layer by layer, capturing every failure.

Runs identification and tracking on ``datasets/forecast_bust.nc`` (28 steps, about
15 s), saves a catalogue to the given directory (reused on later runs), then renders
each explorer layer and the assembled app headlessly and prints OK / FAIL per step
with the exception. No browser is needed. Run from the repository root:

    python scripts/diag_explorer_repro.py /tmp/waper_explorer_cat

Written 2026-11-14 while diagnosing the broken explorer; see the findings recorded
at the bottom of this file.
"""
import os
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
import holoviews as hv
import xarray as xr

from waper import Waper
from waper.interface import explorer
from waper.io.catalogue import load_catalogue, save_catalogue

cat_dir = sys.argv[1]
ds = xr.open_dataset("datasets/forecast_bust.nc")
KW = {"scalar_name": "v", "latitude_label": "latitude", "longitude_label": "longitude", "time_label": "time",
          "clip_value": 2, "extrema_threshold": 10, "min_latitude": 20, "max_latitude": 80,
          "node_pruning_threshold": 20, "edge_pruning_threshold": 0.02, "max_edge_weight": 1,
          "track_pruning_threshold": 8000, "penalty_length_scale_km": 4000}
os.makedirs(cat_dir, exist_ok=True)
if not os.path.exists(os.path.join(cat_dir, "meta.json")):
    t0 = time.time()
    w = Waper(ds, **KW)
    w.identify_rwps()
    w.track_rwps()
    save_catalogue(w, cat_dir, meta={"units": "m s**-1", "dt_hours": 6})
    print(f"pipeline + save: {time.time() - t0:.1f}s for {ds.sizes['time']} steps")
print("catalogue files:", sorted(os.listdir(cat_dir)))
cat = load_catalogue(cat_dir)
print("meta:", cat.meta)
for name in ("nodes", "edges", "rwps"):
    df = getattr(cat, name)()
    print(name, df.shape, list(df.columns)[:12])
print("track_durations:", cat.track_durations().head(5).to_dict("records"))

hv.extension("bokeh")


def attempt(label, fn):
    t0 = time.time()
    try:
        out = fn()
        print(f"OK   {label}  ({time.time() - t0:.2f}s)  -> {type(out).__name__}")
        return out
    except Exception as exc:
        tb = traceback.format_exc().strip().splitlines()
        print(f"FAIL {label}: {type(exc).__name__}: {str(exc)[:300]}")
        print("     at", [ln.strip() for ln in tb if "waper/" in ln or "explorer_repro" in ln][-2:])
        return None


for layer, fn in (("nodes", lambda: hv.render(explorer.nodes_layer(cat, 5))),
                  ("edges", lambda: hv.render(explorer.edges_layer(cat, 5))),
                  ("polygons", lambda: hv.render(explorer.polygons_layer(cat, 5))),
                  ("field", lambda: hv.render(explorer.field_layer(ds["v"], 5)))):
    attempt(f"layer {layer}", fn)

app = attempt("RWPExplorer(no field)", lambda: explorer.RWPExplorer(cat, n_times=ds.sizes["time"]))
if app is not None:
    fig = attempt("render map (no field)", lambda: hv.render(app._map.object))
    if fig is not None:
        print("     x_range", fig.x_range.start, fig.x_range.end, " y_range", fig.y_range.start, fig.y_range.end,
              " renderers", len(fig.renderers))
    def step():
        app.time = 6
        return hv.render(app._map.object)
    attempt("step time 5->6", step)
    def select():
        app._track_table.selection = [0]
        return hv.render(app._map.object)
    attempt("select track 0", select)
    print("     paths:", len(app._paths), " table rows:", len(app._track_table.value),
          " first path len:", len(app._paths[0]) if app._paths else None)
    print("     table head:", app._track_table.value.head(3).to_dict("records"))

appf = attempt("RWPExplorer(with field)", lambda: explorer.RWPExplorer(cat, n_times=ds.sizes["time"], field_da=ds["v"]))
if appf is not None:
    attempt("render map (with field)", lambda: hv.render(appf._map.object))
    attempt("render hovmoller", lambda: hv.render(appf._hovmoeller.object))

# Findings on 2026-11-14 (numpy 2.5.0, panel 1.9.3, holoviews 1.22.1, geoviews 1.15.1,
# hvplot 0.12.2, bokeh 3.9.1):
#   * "layer field" and "render map (with field)" FAIL: datashader -> numba refuses
#     numpy 2.5 (pyproject caps numpy < 2.5). One failing layer takes the overlay down,
#     and scripts/run_explorer.py always passes a field.
#   * Polygons render as torn outlines and the element reports a PlateCarree CRS, not the
#     stereographic one they were built in (cause of the tearing not confirmed).
#   * Served in a browser, Bokeh logs E-1001: fill_color='rwp_id' is not a column.
#   * No coastlines unless the field layer is on; "responsive mode could not be enabled
#     because fixed height and aspect were specified".
#   * scripts/run_explorer.py requires a `time` dimension; newer files use `valid_time`.
