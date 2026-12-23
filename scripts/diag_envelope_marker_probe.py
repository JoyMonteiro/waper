"""Throwaway probe: do smoothed-envelope maxima give un-welded, continuous packet
tracks on the April 2011 case where the footprint-overlap spine welds?

Two candidate envelope fields, both followed by the same space-time smoothing:
  zimin : zonal Hilbert envelope, wavenumbers 3-11 (what masks.py computes)
  peak  : transform-free "peak-hold" envelope = moving max of |v|
Markers = persistence-filtered local maxima; tracks = gated nearest-neighbour linking.
"""
import sys
from itertools import pairwise

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter1d
from scipy.signal import hilbert

path = sys.argv[1]
ds = xr.open_dataset(path)
v = ds["v"].squeeze(drop=True)
v = v.sel(latitude=slice(80, 20)).isel(latitude=slice(None, None, 4), longitude=slice(None, None, 4))
v = v.assign_coords(longitude=v.longitude % 360).sortby("longitude").sortby("latitude")
times = v["valid_time"].values
lat = v.latitude.values
lon = v.longitude.values
V = v.values.astype("float32")
nt, nlat, nlon = V.shape
dlon = float(lon[1] - lon[0])
print("grid", V.shape, "dlon", dlon, str(times[0])[:13], str(times[-1])[:13])


def zimin(V):
    F = np.fft.fft(V, axis=-1)
    k = np.abs(np.fft.fftfreq(nlon, d=1.0 / nlon))
    F = F * ((k >= 3) & (k <= 11))
    return np.abs(hilbert(np.fft.ifft(F, axis=-1).real, axis=-1)).astype("float32")


def peak_hold(V, lon_win_deg=30.0, lat_win_deg=10.0):
    a = np.abs(V)
    out = np.empty_like(a)
    for j in range(nlat):  # window is constant in km -> widen with latitude
        w = round(lon_win_deg / dlon / max(np.cos(np.radians(lat[j])) / np.cos(np.radians(45)), 0.3))
        out[:, j, :] = maximum_filter(a[:, j, :], size=(1, max(w, 3)), mode="wrap")
    wl = max(round(lat_win_deg / abs(lat[1] - lat[0])), 1)
    return maximum_filter(out, size=(1, wl, 1), mode="nearest")


def smooth(E, sig_lon_deg=10.0, sig_lat_deg=5.0, hours=24):
    E = gaussian_filter(E, sigma=(0, sig_lat_deg / abs(lat[1] - lat[0]), sig_lon_deg / dlon),
                        mode=("nearest", "nearest", "wrap"))
    return uniform_filter1d(E, size=hours, axis=0, mode="nearest")


def persistent_maxima(E2, h, floor):
    """0-dim superlevel-set persistence on a lon-periodic grid (union-find).
    Returns [(i, j, value, persistence)] for maxima with persistence >= h, value >= floor."""
    ny, nx = E2.shape
    order = np.argsort(E2, axis=None)[::-1]
    parent = -np.ones(ny * nx, dtype=np.int64)
    birth = {}
    out = []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    flat = E2.ravel()
    for p in order:
        val = flat[p]
        if val < floor:
            break
        i, j = divmod(p, nx)
        parent[p] = p
        birth[p] = val
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ii, jj = i + di, (j + dj) % nx
            if not (0 <= ii < ny):
                continue
            q = ii * nx + jj
            if parent[q] < 0:
                continue
            ra, rb = find(p), find(q)
            if ra == rb:
                continue
            lo, hi = (ra, rb) if birth[ra] < birth[rb] else (rb, ra)
            if birth[lo] - val >= h:
                out.append((lo // nx, lo % nx, float(birth[lo]), float(birth[lo] - val)))
            parent[lo] = hi
    roots = {find(p) for p in birth}
    for r in roots:
        out.append((r // nx, r % nx, float(birth[r]), float(birth[r] - floor)))
    return [m for m in out if m[3] >= h]


def link(markers_by_t, gate_lon=8.0, gate_lat=6.0):
    tracks, active = [], []
    for t, ms in enumerate(markers_by_t):
        used = set()
        nxt = []
        cands = []
        for ai, tr in enumerate(active):
            la, lo = tr[-1][1], tr[-1][2]
            for mi, (mla, mlo, _val) in enumerate(ms):
                d = ((mlo - lo + 180) % 360) - 180
                if abs(d) <= gate_lon and abs(mla - la) <= gate_lat:
                    cands.append((abs(d) + abs(mla - la), ai, mi))
        taken = set()
        for _, ai, mi in sorted(cands):
            if ai in taken or mi in used:
                continue
            taken.add(ai)
            used.add(mi)
            active[ai].append((t, *ms[mi]))
            nxt.append(active[ai])
        for mi, m in enumerate(ms):
            if mi not in used:
                tr = [(t, *m)]
                tracks.append(tr)
                nxt.append(tr)
        active = nxt
    return tracks


t0 = int(np.searchsorted(times, np.datetime64("2011-04-12T00")))
t1 = int(np.searchsorted(times, np.datetime64("2011-04-19T00")))

for name, fn in (("zimin", zimin), ("peak", peak_hold)):
    E = smooth(fn(V))
    Ew = E[t0:t1]
    for h, floor in ((4.0, 12.0), (6.0, 14.0)):
        mk = []
        for t in range(Ew.shape[0]):
            ms = persistent_maxima(Ew[t], h=h, floor=floor)
            mk.append([(float(lat[i]), float(lon[j]), val) for i, j, val, _ in ms])
        tracks = link(mk)
        n_per_t = np.array([len(m) for m in mk])
        durs = np.array([len(tr) for tr in tracks])
        jumps = []
        for tr in tracks:
            for a, b in pairwise(tr):
                dl = ((b[2] - a[2] + 180) % 360) - 180
                jumps.append(np.hypot(dl * 78.6, (b[1] - a[1]) * 111.3))
        jumps = np.array(jumps)
        print(f"\n== {name}  h={h} floor={floor}  field range in window {Ew.min():.1f}..{Ew.max():.1f}")
        print(f"markers/step: median {np.median(n_per_t):.0f} min {n_per_t.min()} max {n_per_t.max()}")
        print(f"tracks: {len(tracks)}  >=24h: {(durs >= 24).sum()}  >=48h: {(durs >= 48).sum()}  "
              f"median dur {np.median(durs):.0f}h  max {durs.max()}h  ({(durs == Ew.shape[0]).sum()} span whole window)")
        print(f"per-step marker jump km: median {np.median(jumps):.0f} p95 {np.percentile(jumps, 95):.0f} "
              f"max {jumps.max():.0f}  frac>300km/h {(jumps > 300).mean():.3%}")
        for tr in sorted(tracks, key=len, reverse=True)[:8]:
            lons_u = np.unwrap(np.radians([s[2] for s in tr]))
            lons_u = np.degrees(lons_u)
            hrs = np.array([s[0] for s in tr], dtype=float)
            slope = np.polyfit(hrs, lons_u, 1)[0] if len(tr) > 3 else float("nan")
            print(f"  len {len(tr):4d}h  t{tr[0][0]:3d}-{tr[-1][0]:3d}  lon {tr[0][2]:6.1f} -> {tr[-1][2]:6.1f}  "
                  f"lat {tr[0][1]:.0f}->{tr[-1][1]:.0f}  speed {slope:+.2f} deg/h  peak {max(s[3] for s in tr):.1f}")
