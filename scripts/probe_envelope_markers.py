"""Envelope-marker probe: tracking reset plan, Task 0.2.

Replaces the three throwaway probes of 2026-11-14 (``diag_envelope_marker_probe.py``,
``diag_tilt_probe.py``, ``diag_monogenic_marker_probe.py``) with one pipeline, run on
April 12-18 2011 only (the G0 windows stay unseen):

    v (1 degree) -> amplitude field E -> spatial smoothing -> 24 h running mean
      -> persistence-filtered maxima ("markers") -> gated nearest-neighbour linking

Amplitude fields, both on the same 1-degree grid (SHTns, regular grid with poles):
  monogenic : f_b = v band-passed to total wavenumber n in [4, 24] (truncation 42);
              chi = f_b / sqrt(n (n + 1)); E = sqrt(f_b**2 + |grad chi|**2)
  zonal     : per latitude, v band-passed to zonal wavenumber [3, 11]; E = |analytic signal|

Three parts:
  A  synthetic packets on the sphere: recovered peak and number of maxima vs axis tilt
  B  real data: share of strong |v| extrema where E < |v| / 2
  C  marker tracks, with a ladder that changes one ingredient of the 2026-11-14 probes at a
     time (subsample -> block mean, Gaussian -> T21, 80 -> 75 degrees, flat -> great circle,
     then markers must be maxima of the uncut field)

    python scripts/probe_envelope_markers.py datasets/forecast_bust_hourly.nc OUTDIR

The pipeline functions are imported by ``scripts/gate_g0.py``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shtns
import xarray as xr
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter1d
from scipy.signal import hilbert

from waper.io.fields import load_v

# --------------------------------------------------------------------------- grid and SHT
NLAT, NLON, LMAX = 181, 360, 42
LAT = np.linspace(90.0, -90.0, NLAT)
LON = np.arange(NLON, dtype=float)
NH = slice(0, 91)
LAT_NH = LAT[NH]  # 90 ... 0
EARTH_RADIUS_KM = 6371.0
KM_PER_DEG_LAT = 111.32

_SH = shtns.sht(LMAX, LMAX)
_SH.set_grid(NLAT, NLON, shtns.sht_reg_poles | shtns.SHT_PHI_CONTIGUOUS, 1e-10)
_ell = _SH.l.astype(float)
with np.errstate(divide="ignore"):
    _INV = np.where(_ell > 0, 1.0 / np.sqrt(_ell * (_ell + 1.0)), 0.0)


def to_globe(f_nh: np.ndarray) -> np.ndarray:
    """NH field (rows 90..0) to a global field by even reflection across the equator."""
    return np.concatenate([f_nh, f_nh[-2::-1]], axis=0)


def _analys(f_nh: np.ndarray) -> np.ndarray:
    return _SH.analys(np.ascontiguousarray(to_globe(f_nh), dtype=float))


def monogenic(f_nh: np.ndarray, band: tuple[int, int] = (4, 24)) -> np.ndarray:
    s = _analys(f_nh) * ((_ell >= band[0]) & (_ell <= band[1]))
    fb = _SH.synth(s)
    g_theta, g_phi = _SH.synth_grad(s * _INV)
    return np.sqrt(fb**2 + g_theta**2 + g_phi**2)[NH]


def zonal(f_nh: np.ndarray, band: tuple[int, int] = (3, 11)) -> np.ndarray:
    F = np.fft.fft(f_nh, axis=-1)
    k = np.abs(np.fft.fftfreq(f_nh.shape[-1], d=1.0 / f_nh.shape[-1]))
    fb = np.fft.ifft(F * ((k >= band[0]) & (k <= band[1])), axis=-1).real
    return np.abs(hilbert(fb, axis=-1))


FIELDS = {"monogenic": monogenic, "zonal": zonal}


def t21(E_nh: np.ndarray, ntrunc: int = 21) -> np.ndarray:
    """Triangular truncation T<ntrunc> of an NH field, via even reflection."""
    return _SH.synth(_analys(E_nh) * (_ell <= ntrunc))[NH]


# --------------------------------------------------------------------------- loading
def _interp_to_grid(da: xr.DataArray) -> xr.DataArray:
    """Block-mean field (centres offset from whole degrees) onto the integer 1-degree grid."""
    lon = da.longitude.values
    padded = xr.concat(
        [da.isel(longitude=[-1]).assign_coords(longitude=[lon[-1] - 360.0]), da,
         da.isel(longitude=[0]).assign_coords(longitude=[lon[0] + 360.0])],
        dim="longitude",
    )
    out = padded.interp(longitude=LON)
    return out.interp(latitude=LAT_NH, kwargs={"fill_value": "extrapolate"})


def load_nh(path: str | Path, start: str, end: str, method: str = "block",
            chunk_hours: int = 48) -> xr.DataArray:
    """NH v on the integer 1-degree grid (rows 90..0, lon 0..359), loaded chunk by chunk.

    ``method="block"``: 4x4 block mean (project convention), then linear interpolation by the
    0.375-degree offset onto whole degrees. ``method="subsample"``: every fourth 0.25-degree
    point, as the 2026-11-14 probes did.
    """
    lazy = load_v(path, hemisphere="north", start=start, end=end, coarsen=None)
    times = lazy.time.values
    parts = []
    for i in range(0, len(times), chunk_hours):
        sub = lazy.isel(time=slice(i, i + chunk_hours))
        if method == "block":
            sub = sub.load()
            blk = sub.coarsen(latitude=4, longitude=4, boundary="trim").mean()  # type: ignore[attr-defined]
            parts.append(_interp_to_grid(blk.sortby("longitude")))
        elif method == "subsample":
            parts.append(sub.sel(latitude=LAT_NH, longitude=LON).load())
        else:
            raise ValueError(method)
    return xr.concat(parts, dim="time").transpose("time", "latitude", "longitude")


# --------------------------------------------------------------------------- pipeline
def amplitude(V: np.ndarray, field: str) -> np.ndarray:
    fn = FIELDS[field]
    return np.stack([fn(V[t]) for t in range(V.shape[0])])


def smooth(E: np.ndarray, spatial: str = "t21", hours: int = 24) -> np.ndarray:
    if spatial == "t21":
        E = np.stack([t21(E[t]) for t in range(E.shape[0])])
    elif spatial == "gaussian":  # the 2026-11-14 stand-in: sigma 5 deg lat, 10 deg lon
        E = gaussian_filter(E, sigma=(0, 5, 10), mode=("nearest", "nearest", "wrap"))
    else:
        raise ValueError(spatial)
    return uniform_filter1d(E, size=hours, axis=0, mode="nearest") if hours > 1 else E


def persistent_maxima(E2: np.ndarray, h: float, floor: float) -> list[tuple[int, int, float, float]]:
    """0-dim persistence of superlevel sets on a longitude-periodic grid (union-find).

    A maximum's persistence is its height above the saddle where its component joins one
    with a higher maximum (for the highest maximum of a component: its height above
    ``floor``). Returns (row, col, value, persistence) with persistence >= h, value >= floor.
    """
    ny, nx = E2.shape
    order = np.argsort(E2, axis=None)[::-1]
    parent = -np.ones(ny * nx, dtype=np.int64)
    birth: dict[int, float] = {}
    out = []

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    flat = E2.ravel()
    for p in order:
        val = float(flat[p])
        if val < floor:
            break
        i, j = divmod(int(p), nx)
        parent[p] = p
        birth[int(p)] = val
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ii, jj = i + di, (j + dj) % nx
            if not 0 <= ii < ny:
                continue
            q = ii * nx + jj
            if parent[q] < 0:
                continue
            ra, rb = find(int(p)), find(q)
            if ra == rb:
                continue
            lo, hi = (ra, rb) if birth[ra] < birth[rb] else (rb, ra)
            if birth[lo] - val >= h:
                out.append((lo // nx, lo % nx, birth[lo], birth[lo] - val))
            parent[lo] = hi
    for r in {find(p) for p in birth}:
        out.append((r // nx, r % nx, birth[r], birth[r] - floor))
    return [m for m in out if m[3] >= h]


def markers(E: np.ndarray, h: float, floor: float, lat_min: float = 20.0,
            lat_max: float = 75.0, interior: bool = True) -> list[list[tuple[float, float, float]]]:
    """Per timestep, markers (lat, lon, value) using only rows with lat_min <= lat <= lat_max.

    With ``interior=True`` a marker must also be a local maximum of the *uncut* field over its
    3 x 3 neighbourhood. Without that, a cut row next to higher values outside the band (the
    polar spikes of the monogenic envelope just poleward of 75 degrees) becomes a ridge of
    spurious maxima on the cut line.
    """
    lat = LAT_NH
    rows = np.nonzero((lat >= lat_min) & (lat <= lat_max))[0]
    out = []
    for t in range(E.shape[0]):
        ms = persistent_maxima(E[t, rows], h, floor)
        if interior:
            peak = E[t] >= maximum_filter(E[t], size=3, mode=("nearest", "wrap"))
            ms = [m for m in ms if peak[rows[m[0]], m[1]]]
        out.append([(float(LAT_NH[rows[i]]), float(LON[j]), v) for i, j, v, _ in ms])
    return out


def link(mk: list[list[tuple[float, float, float]]], gate_lon: float = 8.0,
         gate_lat: float = 6.0) -> list[list[tuple[int, float, float, float]]]:
    """The 2026-11-14 linker: greedy nearest neighbour inside a degree box, no coasting."""
    tracks: list[list[tuple[int, float, float, float]]] = []
    active: list[list[tuple[int, float, float, float]]] = []
    for t, ms in enumerate(mk):
        cands = []
        for ai, tr in enumerate(active):
            la, lo = tr[-1][1], tr[-1][2]
            for mi, (mla, mlo, _) in enumerate(ms):
                d = ((mlo - lo + 180) % 360) - 180
                if abs(d) <= gate_lon and abs(mla - la) <= gate_lat:
                    cands.append((abs(d) + abs(mla - la), ai, mi))
        taken, used, nxt = set(), set(), []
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


# --------------------------------------------------------------------------- statistics
def gc_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def flat_km(lat1, lon1, lat2, lon2):
    """The 2026-11-14 distance: 78.6 km per degree of longitude at every latitude."""
    dl = ((np.asarray(lon2) - np.asarray(lon1) + 180) % 360) - 180
    return np.hypot(dl * 78.6, (np.asarray(lat2) - np.asarray(lat1)) * 111.3)


def track_speed(tr) -> tuple[float, float]:
    """Least-squares slope of unwrapped longitude against time: (deg/h, m/s at mean latitude)."""
    hrs = np.array([s[0] for s in tr], dtype=float)
    lon_u = np.degrees(np.unwrap(np.radians([s[2] for s in tr])))
    slope = float(np.polyfit(hrs, lon_u, 1)[0])
    lat_m = float(np.mean([s[1] for s in tr]))
    return slope, slope * KM_PER_DEG_LAT * np.cos(np.radians(lat_m)) / 3.6


@dataclass
class Summary:
    markers_median: float
    markers_min: int
    markers_max: int
    n_tracks: int
    tracks_ge24h: int
    tracks_ge48h: int
    longest_h: int
    step_km_median: float
    step_km_p95: float
    step_km_max: float
    frac_steps_gt300km: float
    n_speed_tracks: int
    frac_eastward: float
    speed_ms_median: float
    speed_ms_min: float
    speed_ms_max: float


def summarise(mk, tracks, dt_hours: float = 1.0, distance: str = "gc",
              min_speed_hours: int = 24) -> Summary:
    """Statistics of one run. Speeds use tracks lasting at least ``min_speed_hours``."""
    dist = gc_km if distance == "gc" else flat_km
    n = np.array([len(m) for m in mk])
    durs = np.array([len(tr) for tr in tracks]) * dt_hours
    steps = np.concatenate([
        dist(np.array([s[1] for s in tr[:-1]]), np.array([s[2] for s in tr[:-1]]),
             np.array([s[1] for s in tr[1:]]), np.array([s[2] for s in tr[1:]])) / dt_hours
        for tr in tracks if len(tr) > 1
    ] or [np.array([np.nan])])
    sp = np.array([track_speed(tr)[1] for tr in tracks if len(tr) * dt_hours >= min_speed_hours])
    return Summary(
        markers_median=float(np.median(n)), markers_min=int(n.min()), markers_max=int(n.max()),
        n_tracks=len(tracks), tracks_ge24h=int((durs >= 24).sum()),
        tracks_ge48h=int((durs >= 48).sum()), longest_h=int(durs.max()) if len(durs) else 0,
        step_km_median=float(np.nanmedian(steps)), step_km_p95=float(np.nanpercentile(steps, 95)),
        step_km_max=float(np.nanmax(steps)), frac_steps_gt300km=float(np.nanmean(steps > 300)),
        n_speed_tracks=int(sp.size), frac_eastward=float((sp > 0).mean()) if sp.size else np.nan,
        speed_ms_median=float(np.median(sp)) if sp.size else np.nan,
        speed_ms_min=float(sp.min()) if sp.size else np.nan,
        speed_ms_max=float(sp.max()) if sp.size else np.nan,
    )


def tracks_frame(tracks, times, **tags) -> pd.DataFrame:
    rows = [dict(tags, track=k, time=times[s[0]], lat=s[1], lon=s[2], value=s[3])
            for k, tr in enumerate(tracks) for s in tr]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- settings
SETTINGS = {  # name -> (kind, h, floor); "rel" values are fractions of the band's 99th pct
    "abs_h4_f12": ("abs", 4.0, 12.0),
    "abs_h6_f14": ("abs", 6.0, 14.0),
    "plan_h5_f14": ("abs", 5.0, 14.0),
    "rel_p99": ("rel", 0.12, 0.35),
}
LADDER = {  # rung -> (input, spatial smoothing, lat_max, distance, interior-maxima rule)
    "R0 2026-11-14 replica": ("subsample", "gaussian", 80.0, "flat", False),
    "R1 block mean": ("block", "gaussian", 80.0, "flat", False),
    "R2 + T21": ("block", "t21", 80.0, "flat", False),
    "R3 + 75 deg cut": ("block", "t21", 75.0, "flat", False),
    "R4 + great circle": ("block", "t21", 75.0, "gc", False),
    "R5 + interior maxima (final)": ("block", "t21", 75.0, "gc", True),
}


def thresholds(E: np.ndarray, setting: str, lat_max: float, lat_min: float = 20.0):
    kind, h, floor = SETTINGS[setting]
    if kind == "abs":
        return h, floor
    lat = LAT_NH
    rows = (lat >= lat_min) & (lat <= lat_max)
    ref = float(np.percentile(E[:, rows], 99))
    return h * ref, floor * ref


# --------------------------------------------------------------------------- parts A, B
def sphere_packet(alpha, phase_tilt=0.0, lon0=180.0, lat0=45.0, lam=30.0, ls=18.0, ln=7.0,
                  a0=30.0):
    """Packet on the sphere (NH rows), axis rotated alpha from zonal; returns (v, envelope)."""
    lat, lon = np.meshgrid(LAT_NH, LON, indexing="ij")
    dx = (((lon - lon0 + 180) % 360) - 180) * np.cos(np.radians(lat0))
    dy = lat - lat0
    a = np.radians(alpha)
    s = dx * np.cos(a) + dy * np.sin(a)
    n = -dx * np.sin(a) + dy * np.cos(a)
    env = a0 * np.exp(-(s**2) / (2 * ls**2) - n**2 / (2 * ln**2))
    b = np.radians(alpha + phase_tilt)
    return env * np.cos(2 * np.pi / lam * (dx * np.cos(b) + dy * np.sin(b))), env


def part_a() -> pd.DataFrame:
    cases = [(f"axis {a} deg", a, 0.0) for a in (0, 15, 30, 45, 60)]
    cases += [("axis 0, phase tilt 30 deg", 0, 30.0), ("axis 0, phase tilt 50 deg", 0, 50.0)]
    band = (LAT_NH >= 5) & (LAT_NH <= 85)
    rows = []
    for name, alpha, ptilt in cases:
        f, _ = sphere_packet(alpha, ptilt)
        row = {"case": name}
        for field, fn in FIELDS.items():
            E = fn(f)
            row[f"{field}_peak"] = float(E[band].max())
            row[f"{field}_maxima"] = len(persistent_maxima(E[band], h=2.0, floor=10.0))
        rows.append(row)
    return pd.DataFrame(rows)


def part_b(V: np.ndarray, every: int = 6) -> dict:
    band = (LAT_NH >= 25) & (LAT_NH <= 75)
    ratios: dict[str, list[float]] = {k: [] for k in FIELDS}
    n = 0
    for t in range(0, V.shape[0], every):
        a = np.abs(V[t])
        pk = (a == maximum_filter(a, size=(9, 13), mode=("nearest", "wrap"))) & (a >= 20)
        pk &= band[:, None]
        idx = np.nonzero(pk)
        n += idx[0].size
        for field, fn in FIELDS.items():
            ratios[field].extend((fn(V[t])[idx] / a[idx]).tolist())
    return {"n_extrema": n, **{f"{k}_frac_below_half": float(np.mean(np.array(r) < 0.5))
                                for k, r in ratios.items()},
            **{f"{k}_median_ratio": float(np.median(r)) for k, r in ratios.items()}}


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--start", default="2011-04-12T00")
    ap.add_argument("--end", default="2011-04-18T23")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("== Part A: synthetic packets, true peak 30 m/s")
    a = part_a()
    print(a.to_markdown(index=False, floatfmt=".1f"))
    a.to_csv(out / "part_a.csv", index=False)

    inputs = {m: load_nh(args.data, args.start, args.end, method=m) for m in ("block", "subsample")}
    times = inputs["block"].time.values
    print(f"\nloaded {len(times)} hourly steps, {str(times[0])[:13]} .. {str(times[-1])[:13]}")

    print("\n== Part B: strong extrema (|v| >= 20 m/s, 25-75N, 6-hourly), block-mean input")
    b = part_b(inputs["block"].values.astype(float))
    print(json.dumps(b, indent=1))

    smoothed: dict[tuple[str, str, str], np.ndarray] = {}
    rows, frames = [], []
    for rung, (inp, spatial, lat_max, distance, interior) in LADDER.items():
        for field in FIELDS:
            key = (inp, spatial, field)
            if key not in smoothed:
                smoothed[key] = smooth(amplitude(inputs[inp].values.astype(float), field), spatial)
            E = smoothed[key]
            for setting in SETTINGS:
                h, floor = thresholds(E, setting, lat_max)
                mk = markers(E, h, floor, lat_max=lat_max, interior=interior)
                tracks = link(mk)
                s = summarise(mk, tracks, distance=distance)
                rows.append({"rung": rung, "field": field, "setting": setting, "h": h,
                             "floor": floor, **asdict(s)})
                if rung.startswith("R5"):
                    frames.append(tracks_frame(tracks, times, field=field, setting=setting))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "part_c_summary.csv", index=False)
    pd.concat(frames).to_csv(out / "tracks.csv", index=False)
    cols = ["rung", "field", "setting", "markers_median", "step_km_median", "step_km_p95",
            "step_km_max", "frac_steps_gt300km", "longest_h", "tracks_ge48h", "frac_eastward",
            "speed_ms_median"]
    print("\n== Part C: marker tracks")
    print(summ[cols].to_markdown(index=False, floatfmt=".3g"))
    with open(out / "part_b.json", "w") as fh:
        json.dump(b, fh, indent=1)


if __name__ == "__main__":
    main()
