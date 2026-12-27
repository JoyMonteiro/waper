"""Gate G0 of the tracking reset plan: the envelope-marker probe repeated on untouched data.

PRE-REGISTERED. Everything in the CONFIGURATION block below was fixed and committed before
this script was first run. Do not change it after seeing a result; record the miss instead
(plan §7, rule 5).

Bars (plan §7, "Gate G0"), applied to each window and each amplitude field separately:
  B1  jump fraction: share of linked hourly steps longer than 300 km (great circle)  <= 5%
  B2  no marker track longer than 25 days (600 h)
  B3  median markers per timestep between 1 and 8 (inclusive)
  B4  >= 80% of tracks lasting >= 24 h move east (least-squares slope of unwrapped
      longitude against time > 0)
A field passes G0 if it passes all four bars in every window.
Default-field rule (plan §7): `monogenic` stays the default if it passes; if it fails and
`zonal` passes, the default flips to `zonal` and the flip is recorded in assessments/; if both
fail, G0 fails: stop, write it up, do not start Phase 2.

    python scripts/gate_g0.py OUTDIR
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from probe_envelope_markers import (
    FIELDS,
    amplitude,
    link,
    load_nh,
    markers,
    smooth,
    summarise,
    tracks_frame,
)

# ------------------------------------------------------------------ CONFIGURATION (frozen)
WINDOWS = {  # name -> (file, first hour, last hour); NH only, each window smoothed on its own
    "apr2011_early": ("datasets/forecast_bust_hourly.nc", "2011-04-01T00", "2011-04-11T23"),
    "apr2011_late": ("datasets/forecast_bust_hourly.nc", "2011-04-19T00", "2011-04-30T23"),
    "jan2024_nh": ("datasets/validation.nc", "2024-01-01T00", "2024-01-31T23"),
}
PIPELINE = {  # the Task 0.2 final rung (R5), plan §4.3 thresholds
    "input": "block",        # 4x4 block mean, interpolated onto the whole-degree SHTns grid
    "spatial": "t21",
    "hours": 24,
    "h": 5.0,                # marker persistence, m/s
    "floor": 14.0,           # marker floor, m/s
    "lat_min": 20.0,
    "lat_max": 75.0,
    "interior": True,        # markers must be 3x3 maxima of the uncut field
    "gate_lon": 8.0,         # the 2026-11-14 greedy linker
    "gate_lat": 6.0,
}
BARS = {"max_jump_frac": 0.05, "max_track_h": 600, "markers_median": (1, 8),
        "min_east_frac": 0.80, "min_speed_hours": 24}
# ------------------------------------------------------------------------------------------


def bars(s) -> dict[str, bool]:
    return {
        "B1_jump_frac": s.frac_steps_gt300km <= BARS["max_jump_frac"],
        "B2_longest": s.longest_h <= BARS["max_track_h"],
        "B3_markers": BARS["markers_median"][0] <= s.markers_median <= BARS["markers_median"][1],
        "B4_eastward": s.frac_eastward >= BARS["min_east_frac"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = PIPELINE
    rows, frames = [], []
    for wname, (path, start, end) in WINDOWS.items():
        da = load_nh(path, start, end, method=p["input"])
        times = da.time.values
        V = da.values.astype(float)
        print(f"{wname}: {len(times)} h, {str(times[0])[:13]} .. {str(times[-1])[:13]}", flush=True)
        for field in FIELDS:
            E = smooth(amplitude(V, field), p["spatial"], p["hours"])
            mk = markers(E, p["h"], p["floor"], p["lat_min"], p["lat_max"], p["interior"])
            tracks = link(mk, p["gate_lon"], p["gate_lat"])
            s = summarise(mk, tracks, distance="gc", min_speed_hours=BARS["min_speed_hours"])
            b = bars(s)
            rows.append({"window": wname, "field": field, **asdict(s), **b, "pass": all(b.values())})
            frames.append(tracks_frame(tracks, times, window=wname, field=field))
            print(f"  {field}: {b}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "g0_results.csv", index=False)
    pd.concat(frames).to_csv(out / "g0_tracks.csv", index=False)
    verdict = {f: bool(res[res.field == f]["pass"].all()) for f in FIELDS}
    if verdict["monogenic"]:
        default = "monogenic"
    elif verdict["zonal"]:
        default = "zonal (flipped)"
    else:
        default = None
    summary = {"field_passes": verdict, "default_field": default, "g0_pass": default is not None,
               "config": {"windows": WINDOWS, "pipeline": PIPELINE, "bars": BARS}}
    (out / "g0_verdict.json").write_text(json.dumps(summary, indent=1))
    cols = ["window", "field", "markers_median", "frac_steps_gt300km", "longest_h",
            "n_speed_tracks", "frac_eastward", "speed_ms_median", "B1_jump_frac", "B2_longest",
            "B3_markers", "B4_eastward", "pass"]
    print(res[cols].to_markdown(index=False, floatfmt=".3g"))
    print(json.dumps({k: summary[k] for k in ("field_passes", "default_field", "g0_pass")}))


if __name__ == "__main__":
    main()
