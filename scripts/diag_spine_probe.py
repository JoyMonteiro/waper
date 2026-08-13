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
    state = (w, tracks, float(np.diff(ds["longitude"].values)[0]))
    try:
        with open(CACHE, "wb") as fh:
            pickle.dump(state, fh)
        print(f"Cached -> {CACHE}")
    except Exception as exc:  # vtk handles are not always picklable
        print(f"Could not cache state ({exc}); continuing uncached.")
        if os.path.exists(CACHE):
            os.remove(CACHE)
    return state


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
                "spacing_deg_median": (float(np.median(spacing_deg))
                                       if len(spacing_deg) else float("nan")),
                "spacing_deg_min": (float(spacing_deg.min())
                                    if len(spacing_deg) else float("nan")),
                "spacing_deg_max": (float(spacing_deg.max())
                                    if len(spacing_deg) else float("nan")),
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
    frac_fittable = float(((df["n_nodes"] >= 5) &
                           (df[["n_max", "n_min"]].min(axis=1) >= 2)).mean()) \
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
