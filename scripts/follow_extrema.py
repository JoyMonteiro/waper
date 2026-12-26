"""Follow every ridge and trough maximum of v, however weak, with and without motion vectors.

    PYTHONPATH=.:scripts python scripts/follow_extrema.py

ERA5, 12-18 October 2024, hourly, 1 degree, 20-80N; no smoothing of the maxima and no threshold.
  nearest : a maximum continues as the closest maximum of the same sign at the later hour.
  vector  : the same, after moving it hour by hour with the motion vector of the pattern around it: the
            least-squares solution of v_t + u v_x + w v_y = 0 under a Gaussian window (300 or 600 km).
A match is one-to-one if each maximum is the other's closest. Hourly tracks chain one-to-one matches
within 200 km. Exploration on one week: no pass mark was set.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter

from waper.io.fields import load_v

DY, RADIUS = 111.195, 6371.0
SOURCE = "datasets/era5_300hPa/1deg_hourly/v300_202410.nc"


def load():
    v = load_v(SOURCE, start="2024-10-12T00", end="2024-10-18T23", coarsen=None).load()
    v = v.sortby("latitude", ascending=False)
    v = v.sel(latitude=v.latitude > 5)
    return v.values.astype(float), v.latitude.values, v.longitude.values


def blur(a, km, cos):
    a = gaussian_filter1d(a, km / DY, axis=0, mode="nearest")
    return np.array([gaussian_filter1d(row, km / (DY * c), mode="wrap") for row, c in zip(a, cos, strict=True)])


def flow(a, b, km, cos):
    """Eastward and northward motion of the pattern, km per hour."""
    mean, change = blur((a + b) / 2, 100, cos), blur(b - a, 100, cos)
    gx = (np.roll(mean, -1, 1) - np.roll(mean, 1, 1)) / (2 * DY * cos[:, None])
    gy = -np.gradient(mean, axis=0) / DY
    xx, xy, yy, xt, yt = (blur(p, km, cos) for p in (gx * gx, gx * gy, gy * gy, gx * change, gy * change))
    extra = 0.02 * (xx + yy)
    det = (xx + extra) * (yy + extra) - xy * xy
    return -((yy + extra) * xt - xy * yt) / det, -((xx + extra) * yt - xy * xt) / det


def vertex(before, here, after):
    curve = before - 2 * here + after
    return np.where(curve < 0, np.clip(0.5 * (before - after) / np.where(curve < 0, curve, -1), -0.5, 0.5), 0)


def peaks(field, lat, lon):
    """Ridge maxima, then trough maxima: longitude, latitude, strength, row, column."""
    out = []
    for z in (field, -field):
        i, j = np.nonzero((z >= maximum_filter(z, size=3, mode=("nearest", "wrap"))) & (z > 0))
        ok = (lat[i] >= 20) & (lat[i] <= 80) & (i > 0) & (i < len(lat) - 1)
        i, j = i[ok], j[ok]
        x = lon[j] + vertex(z[i, j - 1], z[i, j], z[i, (j + 1) % len(lon)])
        out.append((x, lat[i] - vertex(z[i - 1, j], z[i, j], z[i + 1, j]), z[i, j], i, j))
    return out


def distance(p, q):
    a, b = np.deg2rad(p[1])[:, None], np.deg2rad(q[1])[None]
    c = np.cos(np.deg2rad(p[0][:, None] - q[0][None]))
    return RADIUS * np.arccos(np.clip(np.sin(a) * np.sin(b) + np.cos(a) * np.cos(b) * c, -1, 1))


def main() -> None:
    v, lat, lon = load()
    cos, hours = np.cos(np.deg2rad(lat)), len(v)
    found = [peaks(x, lat, lon) for x in v]
    motion = {km: [flow(v[k], v[k + 1], km, cos) for k in range(hours - 1)] for km in (300, 600)}

    def move(p, k, lag, how):
        x, y = p[0].copy(), p[1].copy()
        for h in range(lag if how != "nearest" else 0):
            u, w = motion[how][k + h]
            i = np.clip(np.rint(lat[0] - y).astype(int), 0, len(lat) - 1)
            j = np.rint((x - lon[0]) % 360).astype(int) % 360
            x, y = x + u[i, j] / (DY * np.cos(np.deg2rad(y))), np.clip(y + w[i, j] / DY, 6, 89)
        return x, y

    count = np.array([[len(s[2]), (s[2] >= 20).sum()] for p in found for s in p]).sum(0) / hours
    print(f"maxima per hour, ridges and troughs: {count[0]:.0f}, of 20 m/s or more {count[1]:.0f}")
    for lag in (1, 3, 6, 12):
        for name, low in (("all", 0), (">=20 m/s", 20)):
            match = {}
            for how in ("nearest", 300, 600):
                rows = []
                for k in range(hours - lag):
                    for p, q in zip(found[k], found[k + lag], strict=True):
                        d = distance(move(p, k, lag, how), q)
                        to = d.argmin(1)
                        mutual = d.argmin(0)[to] == np.arange(len(to))
                        rows.append(np.c_[mutual, d.min(1), np.abs(q[2][to] - p[2]), to][p[2] >= low])
                match[how] = m = np.vstack(rows)
                near = (m[:, 0] == 1) & (m[:, 1] < 200)
                print(f"{lag:2d} h {name:9s} {how!s:8s} one-to-one {m[:, 0].mean():.1%}  and within 200 km {near.mean():.1%}")
            a, b = match["nearest"], match[300]
            differ = a[:, 3] != b[:, 3]
            closer = (b[differ, 2] < a[differ, 2]).mean()
            print(f"     matches the vectors (300 km) change {differ.mean():.1%}; vector's closer in strength {closer:.0%}")
    for how in ("nearest", 300):
        done = []
        for g in (0, 1):
            alive = {a: (0, s) for a, s in enumerate(found[0][g][2])}
            for k in range(1, hours):
                p, q = found[k - 1][g], found[k][g]
                d = distance(move(p, k - 1, 1, how), q)
                to, back, new = d.argmin(1), d.argmin(0), {}
                for a, b in enumerate(to):
                    if back[b] == a and d[a, b] < 200:
                        start, top = alive.pop(a)
                        new[b] = (start, max(top, q[2][b]))
                done += [(k - start, top) for start, top in alive.values()]
                alive = {b: new.get(b, (k, s)) for b, s in enumerate(q[2])}
            done += [(hours - start, top) for start, top in alive.values()]
        life, top = np.array(done).T
        strong = life[top >= 20]
        print(f"tracks, {how}: {len(life)}, of 3 h or less {(life <= 3).mean():.0%}; ever 20 m/s: median {np.median(strong):.0f} h, "
              f"share of their hours in tracks of 24 h or more {strong[strong >= 24].sum() / strong.sum():.0%}")
    speed = np.concatenate([np.hypot(*motion[300][k])[s[3], s[4]][s[2] >= 20] for k in range(hours - 1) for s in found[k]])
    print("vector speed at maxima of 20 m/s or more, km/h, median and 90th percentile:", np.percentile(speed, [50, 90]).round())


if __name__ == "__main__":
    main()
