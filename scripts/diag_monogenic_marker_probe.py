"""Throwaway: repeat the April 2011 marker probe with a spherical monogenic envelope,
side by side with the zonal Hilbert envelope, same smoothing / markers / linking."""
import sys
from itertools import pairwise

import numpy as np
import spharm
import xarray as xr
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.signal import hilbert

ds = xr.open_dataset(sys.argv[1])
v = ds["v"].squeeze(drop=True).sel(valid_time=slice("2011-04-10", "2011-04-20T23"))
v = v.isel(latitude=slice(None, None, 4), longitude=slice(None, None, 4))
times = v.valid_time.values
lat_full = v.latitude.values            # 90 .. 0
V = v.values.astype(float)
nt, nlat_f, nlon = V.shape
lon = v.longitude.values % 360
order = np.argsort(lon)
lon = lon[order]

glob_lat = np.concatenate([lat_full, -lat_full[-2::-1]])
sht = spharm.Spharmt(nlon, glob_lat.size, gridtype="regular", rsphere=1.0)
ntr = 42
_, indxn = spharm.getspecindx(ntr)
keep = (indxn >= 4) & (indxn <= 24)
with np.errstate(divide="ignore"):
    scale = np.where(indxn > 0, 1.0 / np.sqrt(indxn * (indxn + 1.0)), 0.0)


def mono(V):
    out = np.empty_like(V)
    for t in range(V.shape[0]):
        g = np.concatenate([V[t], V[t][-2::-1]], axis=0)
        spec = sht.grdtospec(g, ntrunc=ntr) * keep
        fb = sht.spectogrd(spec)
        gx, gy = sht.getgrad(spec * scale)
        out[t] = np.sqrt(fb**2 + gx**2 + gy**2)[:nlat_f]
    return out


def zimin(V):
    F = np.fft.fft(V, axis=-1)
    k = np.abs(np.fft.fftfreq(nlon, d=1.0 / nlon))
    return np.abs(hilbert(np.fft.ifft(F * ((k >= 3) & (k <= 11)), axis=-1).real, axis=-1))


sel = (lat_full >= 20) & (lat_full <= 80)
lat = lat_full[sel][::-1]               # ascending 20..80


def prep(E):
    E = E[:, sel, :][:, ::-1, :][:, :, order]
    E = gaussian_filter(E, sigma=(0, 5.0, 10.0), mode=("nearest", "nearest", "wrap"))
    return uniform_filter1d(E, size=24, axis=0, mode="nearest")


def persistent_maxima(E2, h, floor):
    ny, nx = E2.shape
    flat = E2.ravel()
    order_ = np.argsort(flat)[::-1]
    parent = -np.ones(ny * nx, dtype=np.int64)
    birth, out = {}, []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for p in order_:
        val = flat[p]
        if val < floor:
            break
        i, j = divmod(p, nx)
        parent[p] = p
        birth[p] = val
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ii, jj = i + di, (j + dj) % nx
            if not 0 <= ii < ny:
                continue
            q = ii * nx + jj
            if parent[q] < 0:
                continue
            ra, rb = find(p), find(q)
            if ra == rb:
                continue
            lo, hi = (ra, rb) if birth[ra] < birth[rb] else (rb, ra)
            if birth[lo] - val >= h:
                out.append((lo // nx, lo % nx, float(birth[lo])))
            parent[lo] = hi
    for r in {find(p) for p in birth}:
        if birth[r] - floor >= h:
            out.append((r // nx, r % nx, float(birth[r])))
    return out


def link(mk, gate_lon=8.0, gate_lat=6.0):
    tracks, active = [], []
    for t, ms in enumerate(mk):
        cands = []
        for ai, tr in enumerate(active):
            for mi, (mla, mlo, _) in enumerate(ms):
                d = ((mlo - tr[-1][2] + 180) % 360) - 180
                if abs(d) <= gate_lon and abs(mla - tr[-1][1]) <= gate_lat:
                    cands.append((abs(d) + abs(mla - tr[-1][1]), ai, mi))
        ta, um, nxt = set(), set(), []
        for _, ai, mi in sorted(cands):
            if ai in ta or mi in um:
                continue
            ta.add(ai)
            um.add(mi)
            active[ai].append((t, *ms[mi]))
            nxt.append(active[ai])
        for mi, m in enumerate(ms):
            if mi not in um:
                tr = [(t, *m)]
                tracks.append(tr)
                nxt.append(tr)
        active = nxt
    return tracks


t0 = int(np.searchsorted(times, np.datetime64("2011-04-12T00")))
t1 = int(np.searchsorted(times, np.datetime64("2011-04-19T00")))
for name, fn in (("zimin-zonal", zimin), ("monogenic", mono)):
    Ew = prep(fn(V))[t0:t1]
    # same relative thresholds for both fields: floor = 35% and h = 12% of the window's 99th pct
    ref = np.percentile(Ew, 99)
    floor, h = 0.35 * ref, 0.12 * ref
    mk = [[(float(lat[i]), float(lon[j]), val) for i, j, val in persistent_maxima(Ew[t], h, floor)]
          for t in range(Ew.shape[0])]
    tracks = link(mk)
    npt = np.array([len(m) for m in mk])
    durs = np.array([len(tr) for tr in tracks])
    jumps = np.array([np.hypot((((b[2] - a[2] + 180) % 360) - 180) * 78.6, (b[1] - a[1]) * 111.3)
                      for tr in tracks for a, b in pairwise(tr)])
    print(f"\n== {name}: p99 {ref:.1f}  floor {floor:.1f}  h {h:.1f}")
    print(f"markers/step median {np.median(npt):.0f} (min {npt.min()}, max {npt.max()});  tracks {len(tracks)}, "
          f">=48h {(durs >= 48).sum()}, max {durs.max()}h")
    print(f"jump km: median {np.median(jumps):.0f}  p95 {np.percentile(jumps, 95):.0f}  max {jumps.max():.0f}  "
          f">300 km/h {(jumps > 300).mean():.2%}")
    for tr in sorted(tracks, key=len, reverse=True)[:7]:
        lu = np.degrees(np.unwrap(np.radians([s[2] for s in tr])))
        sl = np.polyfit([s[0] for s in tr], lu, 1)[0] if len(tr) > 3 else float("nan")
        print(f"  {len(tr):4d}h t{tr[0][0]:3d}-{tr[-1][0]:3d}  lon {tr[0][2]:5.0f}->{tr[-1][2]:5.0f}  "
              f"lat {tr[0][1]:.0f}->{tr[-1][1]:.0f}  {sl:+.2f} deg/h  peak {max(s[3] for s in tr):.1f}")
