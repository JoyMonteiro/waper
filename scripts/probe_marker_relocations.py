"""Marker relocations: what breaks the Task 0.2 marker tracks, and what could rejoin them.

Exploration on the development window only (2011-04-12T00 .. 04-18T23). Builds on
``probe_envelope_markers.py`` (rung R5, setting ``plan_h5_f14``: h = 5 m/s, floor = 14 m/s) and
reads its track table. Four parts, each printed and written to a CSV:

  A. relocations.csv   a track ends at hour t-1 and another is born at hour t, and the old end
                       and the new start lie in one connected region of E >= E(new start) - h,
                       with the 75 degree cut applied. Distance, latitude and longitude change,
                       v at both ends.
  B. rejoin.csv        track statistics with each relocation pair given one identity.
  C. smoothing.csv     the same counts, plus phase-locking diagnostics, for the envelope
                       truncated at T21, T15 and T10 (24 h running mean kept).
  D. graph.csv,        for each relocation, the number of pruned-association-graph edges between
     graph_null.csv    the nodes nearest the old end and the new start (nearest node within
                       1000 km), at t-1, t and t+1, for two identification operating points; and
                       the same count for every pair of distinct markers at the same hours.

    python scripts/probe_marker_relocations.py datasets/forecast_bust_hourly.nc \
        datasets/figures/2026-12-12-envelope-marker-probe/tracks.csv OUTDIR
"""

from __future__ import annotations

import argparse
import itertools
import logging
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import probe_envelope_markers as P
from scipy.ndimage import label, uniform_filter1d

from waper.interface.api import WaperConfig, _identify_rwps

H, FLOOR = 5.0, 14.0
START, END = "2011-04-12T00", "2011-04-18T23"
CARRIER_MAX_KM = 1000.0
CUT = P.LAT_NH > 75.0


def ij(lat: float, lon: float) -> tuple[int, int]:
    return int(np.argmin(np.abs(P.LAT_NH - lat))), int(np.rint(lon)) % 360


def connected(E2: np.ndarray, a: tuple[int, int], b: tuple[int, int], level: float) -> bool:
    """Are a and b in one connected region of E2 >= level (periodic in lon, 75N cut)?"""
    m = (level <= E2) & ~CUT[:, None]
    lab, _ = label(np.concatenate([m, m], axis=1))
    la = {lab[a[0], a[1]], lab[a[0], a[1] + 360]} - {0}
    lb = {lab[b[0], b[1]], lab[b[0], b[1] + 360]} - {0}
    return bool(la & lb)


def saddle(E2: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> float:
    """Highest level at which a and b are connected (bisection)."""
    lo, hi = 0.0, float(min(E2[a], E2[b]))
    if not connected(E2, a, b, lo):
        return float("nan")
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if connected(E2, a, b, mid) else (lo, mid)
    return lo


def hour_index(times: np.ndarray, t) -> int:
    return int(np.nonzero(times == np.datetime64(t))[0][0])


def find_relocations(tr: pd.DataFrame, E: np.ndarray, V: np.ndarray, times) -> pd.DataFrame:
    span = tr.groupby("track").agg(t0=("time", "min"), t1=("time", "max"))
    rows = []
    for k, e in span[span.t1 < times[-1]].iterrows():
        last = tr[(tr.track == k) & (tr.time == e.t1)].iloc[0]
        tb = e.t1 + pd.Timedelta(hours=1)
        i = hour_index(times, tb)
        for kb in span[span.t0 == tb].index:
            first = tr[(tr.track == kb) & (tr.time == tb)].iloc[0]
            a, b = ij(last.lat, last.lon), ij(first.lat, first.lon)
            if not connected(E[i], a, b, E[i][b] - H):
                continue
            rows.append({
                "old": int(k), "new": int(kb), "t": tb, "hour": i,
                "lat_old": last.lat, "lon_old": last.lon, "lat_new": first.lat, "lon_new": first.lon,
                "d_km": float(P.gc_km(last.lat, last.lon, first.lat, first.lon)),
                "dlat": float(first.lat - last.lat),
                "dlon": float((first.lon - last.lon + 180) % 360 - 180),
                "E_old": float(E[i][a]), "E_new": float(E[i][b]), "saddle": saddle(E[i], a, b),
                "v_old": float(V[i][a]), "v_new": float(V[i][b])})
    cols = ["old", "new", "t", "hour", "lat_old", "lon_old", "lat_new", "lon_new", "d_km",
            "dlat", "dlon", "E_old", "E_new", "saddle", "v_old", "v_new"]
    R = pd.DataFrame(rows, columns=cols).sort_values("d_km")
    return R.drop_duplicates("new").drop_duplicates("old")  # one partner each, nearest first


def rejoin(tr: pd.DataFrame, R: pd.DataFrame) -> pd.Series:
    parent = {int(k): int(k) for k in tr.track.unique()}

    def root(x: int) -> int:
        while parent[x] != x:
            x = parent[x]
        return x

    for r in R.itertuples():
        parent[int(r.new)] = root(int(r.old))
    return tr.track.map(lambda x: root(int(x)))


def track_stats(tr: pd.DataFrame, key: str) -> dict:
    n, speeds = [], []
    for _, g in tr.groupby(key):
        g = g.sort_values("time")
        n.append(len(g))
        if len(g) < 24:
            continue
        hrs = (g.time - g.time.iloc[0]).dt.total_seconds().to_numpy() / 3600
        lon = np.degrees(np.unwrap(np.radians(g.lon.to_numpy(dtype=float))))
        slope = np.polyfit(hrs, lon, 1)[0]
        speeds.append(slope * P.KM_PER_DEG_LAT * np.cos(np.radians(g.lat.mean())) / 3.6)
    sp = np.array(speeds)
    return {"tracks": len(n), "ge24": len(sp), "ge48": int(np.sum(np.array(n) >= 48)),
                "longest_h": int(max(n)), "median_speed": float(np.median(sp)),
                "east": float(np.mean(sp > 0))}


def phase_lock(tr: pd.DataFrame, V: np.ndarray, times) -> dict:
    """Along tracks >= 24 h: v sign changes per 100 h at the marker, and |v| at the marker
    over the largest |v| within 15 degrees of longitude on the same row."""
    flips = hours = 0
    ratio = []
    for _, g in tr.groupby("track"):
        if len(g) < 24:
            continue
        vs = []
        for r in g.sort_values("time").itertuples():
            a = ij(r.lat, r.lon)
            row = V[hour_index(times, r.time)][a[0]]
            vs.append(row[a[1]])
            near = row[[(a[1] + d) % 360 for d in range(-15, 16)]]
            ratio.append(abs(row[a[1]]) / np.abs(near).max())
        flips += int(np.sum(np.diff(np.sign(vs)) != 0))
        hours += len(vs)
    return {"flips_per_100h": 100 * flips / max(hours, 1), "v_ratio": float(np.median(ratio))}


def carrier(G: nx.Graph, lat: float, lon: float) -> tuple[object, float]:
    best, dist = None, float("inf")
    for n, d in G.nodes(data=True):
        x, y = d["coords"]
        dd = float(P.gc_km(lat, lon, y, x))
        if dd < dist:
            best, dist = n, dd
    return (best if dist <= CARRIER_MAX_KM else None), dist


def edges_between(G: nx.Graph, a, b) -> str:
    if a is None or b is None:
        return "no node"
    try:
        return str(nx.shortest_path_length(G, a, b))
    except nx.NetworkXNoPath:
        return "unconnected"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("tracks")
    ap.add_argument("out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    pd.set_option("display.width", 200)

    da = P.load_nh(args.data, START, END, method="block")
    times = da.time.values
    V = da.values.astype(float)
    tracks = pd.read_csv(args.tracks, parse_dates=["time"])
    tracks = tracks[tracks.setting == "plan_h5_f14"]
    raw = {f: P.amplitude(V, f) for f in P.FIELDS}

    reloc, rejoined, ladder = [], [], []
    for f in P.FIELDS:
        tr = tracks[tracks.field == f].copy()
        E = P.smooth(raw[f], "t21")
        R = find_relocations(tr, E, V, times).assign(field=f)
        reloc.append(R)
        tr["tid"] = rejoin(tr, R)
        for key, label_ in (("track", "as is"), ("tid", "rejoined")):
            rejoined.append(dict(field=f, tracks_as=label_, **track_stats(tr, key)))
        # C. smoothing ladder: markers and tracks rebuilt at each truncation
        for nt in (21, 15, 10):
            Es = np.stack([P.t21(raw[f][t], ntrunc=nt) for t in range(len(times))])
            Es = uniform_filter1d(Es, size=24, axis=0, mode="nearest")
            mk = P.markers(Es, H, FLOOR)
            t2 = P.tracks_frame(P.link(mk), times)
            t2["time"] = pd.to_datetime(t2.time)
            R2 = find_relocations(t2, Es, V, times)
            ends = int((t2.groupby("track").time.max() < times[-1]).sum())
            t2["tid"] = rejoin(t2, R2)
            s0, s1 = track_stats(t2, "track"), track_stats(t2, "tid")
            ladder.append(dict(
                field=f, truncation=f"T{nt}",
                markers_per_step=float(np.median([len(m) for m in mk])),
                tracks_ge24=s0["ge24"], median_speed=s0["median_speed"], east=s0["east"],
                relocations=len(R2), track_ends=ends,
                hop_median_km=float(R2.d_km.median()) if len(R2) else float("nan"),
                meridional_ge10=int((R2.dlat.abs() >= 10).sum()),
                rejoined_speed=s1["median_speed"], rejoined_east=s1["east"],
                **phase_lock(t2, V, times)))
            print("C", ladder[-1], flush=True)

    R = pd.concat(reloc, ignore_index=True)
    print("\nA. relocations (T21)\n", R.drop(columns=["hour"]).round(1).to_string(index=False))
    print("\nB. rejoined\n", pd.DataFrame(rejoined).round(2).to_string(index=False))

    # D. identification connectivity across each relocation
    lat_name, lon_name = "latitude", "longitude"
    base = {"scalar_name": "v", "latitude_label": lat_name, "longitude_label": lon_name,
                "time_label": "time", "clip_value": 2, "extrema_threshold": 10, "min_latitude": 20,
                "max_latitude": 80, "node_pruning_threshold": 20, "max_edge_weight": 1, "debug": False}
    configs = {  # the two operating points in use (plan section 4.3 note)
        "default": WaperConfig(**base, edge_pruning_threshold=3e-5),
        "visualize": WaperConfig(**base, edge_pruning_threshold=0.02,
                                 penalty_length_scale_km=4000.0),
    }
    cache: dict = {}

    def ident(i: int, c: str):
        if (i, c) not in cache:
            cache[(i, c)] = _identify_rwps(da.isel(time=i).rename("v"), configs[c])
        return cache[(i, c)]

    graph_rows, null_rows = [], []
    for r in R.itertuples():
        row = {"field": r.field, "pair": f"{r.old}->{r.new}", "t": r.t, "d_km": r.d_km, "dlat": r.dlat,
                   "dlon": r.dlon}
        for c in configs:
            for off in (-1, 0, 1):
                i = r.hour + off
                if not 0 <= i < len(times):
                    continue
                td = ident(i, c)
                G = td.pruned_graph
                a, da_km = carrier(G, r.lat_old, r.lon_old)
                b, db_km = carrier(G, r.lat_new, r.lon_new)
                row[f"{c}_{off:+d}h"] = edges_between(G, a, b)
                if off == 0:
                    row[f"{c}_carrier_km"] = f"{da_km:.0f}/{db_km:.0f}"
                    row[f"{c}_same_path"] = bool(
                        a is not None and b is not None
                        and any(a in p and b in p for p in td.identified_rwp_paths))
                    tr = tracks[(tracks.field == r.field) & (tracks.time == r.t)]
                    cs = [carrier(G, x.lat, x.lon)[0] for x in tr.itertuples()
                          if x.track != r.new]
                    for x, y in itertools.combinations([n for n in cs if n is not None], 2):
                        if x != y:
                            null_rows.append({"config": c, "edges": edges_between(G, x, y)})
        graph_rows.append(row)
        print("D", row, flush=True)
    Gdf = pd.DataFrame(graph_rows)
    N = pd.DataFrame(null_rows)
    print("\nD. pruned-graph edges between the carriers of each relocation\n",
          Gdf.round(0).to_string(index=False))
    for c, g in N.groupby("config"):
        e = pd.to_numeric(g.edges, errors="coerce").fillna(99)
        print(f"null {c}: {len(e)} pairs of distinct markers; <=1 edge {np.mean(e <= 1):.0%}, "
              f"<=2 edges {np.mean(e <= 2):.0%}, connected {np.mean(e < 99):.0%}")

    R.drop(columns=["hour"]).to_csv(out / "relocations.csv", index=False)
    pd.DataFrame(rejoined).to_csv(out / "rejoin.csv", index=False)
    pd.DataFrame(ladder).to_csv(out / "smoothing.csv", index=False)
    Gdf.to_csv(out / "graph.csv", index=False)
    N.to_csv(out / "graph_null.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
