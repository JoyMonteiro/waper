"""Do packet tracks move with the wave energy or with ridges and troughs?

    PYTHONPATH=.:scripts python scripts/energy_speed.py zoo|real|score OUTDIR

The definitions and the reading of the result are in ``datasets/experiments/2026-12-26-energy-speed.md``,
written before the first run. ``zoo`` and ``real`` write one pickle per scene batch or month; ``score`` pools them.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from probe_cosine_weight import FIELDS as TRIALS
from probe_cosine_weight import config

from waper.evaluation.matching import match
from waper.evaluation.packet import packet_trackset
from waper.io.fields import load_v
from waper.synthetic.scenarios import lean_packets, random_packets, random_scene
from waper.synthetic.scene import Grid, compose
from waper.tracking.packets.amplitude import smooth
from waper.tracking.packets.tracker import track_packets

REPO = Path(__file__).resolve().parents[1]
NAMES = ("total", "monogenic", "zonal")
SOUTH, NORTH, KM = 35.0, 60.0, 111.195
SPEEDS = np.arange(-20.0, 60.5, 0.5)
LAGS = (12, 24, 36, 48, 72)
SHIFT, HOURS = np.arange(-4000, 10001, 200), np.arange(-72, 73, 12)


def curves(field: np.ndarray, lat: np.ndarray, step: float, waves: bool) -> dict:
    """Correlation of a field with itself later and farther east, against the speed that implies.

    ``waves``: keep zonal wavenumbers 4-15 only. Returns the complex correlation and its envelope.
    """
    f = np.fft.rfft(field - field.mean(0), axis=-1)
    k, n = np.arange(f.shape[-1]), field.shape[-1]
    f[..., (k < 4) | (k > 15) if waves else k == 0] = 0
    out = {}
    for lag in LAGS:
        s = round(lag / step)
        power = (np.conj(f[:-s]) * f[s:]).sum(0)
        full = np.zeros((lat.size, n), dtype=complex)
        full[:, :k.size] = 2 * power
        analytic = np.fft.ifft(full, axis=-1)
        wave, size = np.zeros(SPEEDS.size, dtype=complex), np.zeros(SPEEDS.size)
        for row, y in zip(analytic, lat, strict=True):
            shift = SPEEDS * 3.6 * lag / (KM * np.cos(np.deg2rad(y)))
            at, grid, w = shift % 360, np.arange(n + 1) * 360 / n, np.cos(np.deg2rad(y))
            ok = np.abs(shift) <= 180
            row = np.append(row, row[0])
            re, im = np.interp(at, grid, row.real), np.interp(at, grid, row.imag)
            wave += w * (re + 1j * im) * ok
            size += w * np.hypot(re, im) * ok
        out[lag] = (wave, size)
    return out


def moves(steps: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Eastward speed of each track over ``lag`` hours, for every start in 35-60N."""
    s = steps[~steps.coasted][["track_id", "time", "lon", "lat", "amplitude"]]
    later = s.assign(time=s.time - pd.Timedelta(hours=lag))
    m = s.merge(later, on=["track_id", "time"], suffixes=("", "_b"))
    m = m[m.lat.between(SOUTH, NORTH)]
    # the way round the globe that the track took: sum of its small steps
    turns = s.sort_values("time").groupby("track_id").lon.transform(
        lambda x: np.rad2deg(np.unwrap(np.deg2rad(x.to_numpy(float)))))
    whole = dict(zip(zip(s.track_id, s.time, strict=True), turns.loc[s.index], strict=True))
    a = np.array([whole[k] for k in zip(m.track_id, m.time, strict=True)], dtype=float)
    b = np.array([whole[i, t + pd.Timedelta(hours=lag)] for i, t in zip(m.track_id, m.time, strict=True)], dtype=float)
    speed = (b - a) * KM * np.cos(np.deg2rad((m.lat + m.lat_b) / 2)) / (3.6 * lag)
    return pd.DataFrame({"track": m.track_id, "lag": lag, "speed": speed, "weight": (m.amplitude * m.amplitude_b) ** 2})


def around(energy: np.ndarray, lat, lon, times, steps: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Sum over peaks of the energy within 10 degrees of latitude, by distance east and hours from the peak."""
    e = energy - energy.mean(0)
    total, count = np.zeros((HOURS.size, SHIFT.size)), np.zeros(HOURS.size)
    s = steps[~steps.coasted & steps.lat.between(SOUTH, NORTH)]
    where = {t: i for i, t in enumerate(pd.DatetimeIndex(times))}
    for m in s[s.time.dt.hour % 6 == 0].itertuples():
        near = np.abs(lat - m.lat) <= 10
        w = np.cos(np.deg2rad(lat[near]))
        x = (m.lon + SHIFT / (KM * np.cos(np.deg2rad(m.lat)))) % 360
        for h, hour in enumerate(HOURS):
            i = where.get(m.time + pd.Timedelta(hours=int(hour)))
            if i is not None:
                row = w @ e[i][near] / w.sum()
                total[h] += np.interp(x, lon, row, period=360)
                count[h] += 1
    return total, count


def measure(v, energy) -> dict:
    lat = v.latitude.values
    band = (lat >= SOUTH) & (lat <= NORTH)
    step = float((v.time.values[1] - v.time.values[0]) / np.timedelta64(1, "h"))
    return {"v": curves(v.values[:, band].astype(float), lat[band], step, True),
            "energy": curves(energy.values[:, band].astype(float), lat[band], step, False)}


def squared(v):
    e = smooth(TRIALS["total"].compute(v), "t21", 0)
    return e.copy(data=np.maximum(e.values, 0) ** 2)


def zoo_batch(job) -> None:
    seeds, target = job
    if target.exists():
        return
    out = []
    for seed in seeds:
        scene = random_scene(seed)
        packets = lean_packets(*random_packets(seed), seed)
        quiet = compose("quiet", packets, Grid(15.0, 2.5, 6.0))
        true = {p.packet_id: (float(p.c_g), float(p.c_p)) for p in packets
                if not callable(p.c_g) and not callable(p.c_p)}
        t = scene.truth.packets
        t = t[t.lat_c.between(SOUTH, NORTH) & t.packet_id.isin(true)]
        weight = t.amplitude**2 * t.half_width_deg * t.lat_half_deg
        row = {"seed": seed, "noisy": measure(scene.v, squared(scene.v)), "quiet": measure(quiet.v, squared(quiet.v)),
               "truth": pd.DataFrame({"weight": weight, "c_g": t.packet_id.map(lambda i: true[i][0]),  # noqa: B023
                                      "c_p": t.packet_id.map(lambda i: true[i][1])}),  # noqa: B023
               "moves": {}, "packets": {}}
        for name in NAMES:
            result = track_packets(scene.v, config(name))
            row["moves"][name] = pd.concat([moves(result.steps, lag) for lag in (24, 48)])
            pairs, rows = match(scene.truth, packet_trackset(result)).pairs, []
            for packet, mine in pairs[pairs.scored].groupby("packet_id"):
                g = mine[mine.track_id == mine.track_id.value_counts().idxmax()].sort_values("time")
                hours = (g.time - g.time.iloc[0]) / pd.Timedelta("1h")
                if packet in true and hours.iloc[-1] >= 48:
                    scale = KM * np.cos(np.deg2rad(g.lat_c.mean())) / 3.6
                    path = np.rad2deg(np.unwrap(np.deg2rad(g.lon.to_numpy(float))))
                    rows.append((np.polyfit(hours, path, 1)[0] * scale, *true[packet]))
            row["packets"][name] = pd.DataFrame(rows, columns=["track", "c_g", "c_p"])
        out.append(row)
    pd.to_pickle(out, target)


def month(job) -> None:
    name, tracks, every, target = job
    if target.exists():
        return
    v = load_v(REPO / f"datasets/era5_300hPa/1deg_hourly/v300_{name}.nc", start=f"{name[:4]}-{name[4:]}-01T00",
               coarsen=None).isel(time=slice(None, None, every)).load()
    steps = track_packets(v, config(tracks)).steps
    out = {"moves": pd.concat([moves(steps, lag) for lag in (24, 48, 72)]), "steps": steps}
    if tracks == "total":
        energy = squared(v)
        out |= measure(v, energy)
        out["around"] = around(energy.values, v.latitude.values, v.longitude.values, v.time.values, steps)
    pd.to_pickle(out, target)


def middle(m: pd.DataFrame) -> tuple[float, float]:
    """Median speed, plain and weighted."""
    m = m.sort_values("speed")
    share = m.weight.cumsum() / m.weight.sum()
    return float(m.speed.median()), float(m.speed.iloc[int(np.searchsorted(share, 0.5))])


def speeds(parts: list[dict]) -> dict:
    """Energy speed two ways and ridge-trough speed, from the pooled correlations."""
    def best(curve):
        return float(SPEEDS[np.argmax(curve)])

    def crest(wave):
        """Where the phase of the correlation is zero; its largest value is pulled along by the envelope."""
        i = np.flatnonzero((wave.imag[:-1] < 0) & (wave.imag[1:] >= 0) & (np.abs(SPEEDS[:-1]) <= 1500 / (3.6 * 12)))
        i = i[np.argmax(wave.real[i])]
        return float(SPEEDS[i] - 0.5 * wave.imag[i] / (wave.imag[i + 1] - wave.imag[i]))

    return {**{f"envelope of v, {lag} h": best(sum(p["v"][lag][1] for p in parts)) for lag in (24, 36, 48, 72)},
            **{f"squared amplitude, {lag} h": best(sum(p["energy"][lag][0].real for p in parts)) for lag in (24, 48, 72)},
            "ridges and troughs": crest(sum(p["v"][12][0] for p in parts))}


def place(track: float, s: dict) -> float:
    low = s["ridges and troughs"]
    return (track - low) / (s["envelope of v, 48 h"] - low)


def score(out: Path) -> None:
    rng = np.random.default_rng(0)
    zoo = [r for f in sorted(out.glob("zoo_*.pkl")) for r in pd.read_pickle(f)]
    if zoo:
        t = pd.concat([r["truth"] for r in zoo])
        print(f"ZOO, {len(zoo)} scenes. True speeds, weighted by energy: energy {np.average(t.c_g, weights=t.weight):.1f}, "
              f"ridges and troughs {np.average(t.c_p, weights=t.weight):.1f} m/s")
        for kind in ("quiet", "noisy"):
            print(f"  estimated, {kind}: {speeds([r[kind] for r in zoo])}")
        s = speeds([r["noisy"] for r in zoo])
        for name in NAMES:
            m = pd.concat([r["moves"][name] for r in zoo])
            p = pd.concat([r["packets"][name] for r in zoo]).astype(float)

            def fit(x):
                return np.linalg.lstsq(np.c_[x.c_g, x.c_p, np.ones(len(x))], x.track, rcond=None)[0]

            boot = np.array([fit(p.iloc[rng.integers(0, len(p), len(p))]) for _ in range(2000)])
            low, high = np.percentile(boot, [2.5, 97.5], axis=0)
            a, b, c = fit(p)
            plain, weighted = middle(m[m.lag == 48])
            print(f"  {name:9s} tracks {plain:.1f}, weighted {weighted:.1f} m/s, place {place(weighted, s):.2f}; "
                  f"{len(p)} packets: a = {a:.2f} ({low[0]:.2f} to {high[0]:.2f}), "
                  f"b = {b:.2f} ({low[1]:.2f} to {high[1]:.2f}), constant {c:.1f}")
    months = {f.stem.split("_")[1]: pd.read_pickle(f) for f in sorted(out.glob("real_*_total_3.pkl"))}
    if not months:
        return
    s = speeds(list(months.values()))
    print(f"\nERA5, {', '.join(months)}\n  estimated: {s}")
    print("  by month (envelope of v 48 h / squared amplitude 48 h / ridges and troughs):")
    for name, d in months.items():
        x = speeds([d])
        print(f"    {name}  {x['envelope of v, 48 h']:.1f} / {x['squared amplitude, 48 h']:.1f} / {x['ridges and troughs']:.1f}")
    for name in NAMES:
        files = sorted(out.glob(f"real_*_{name}_3.pkl"))
        m = pd.concat([pd.read_pickle(f)["moves"] for f in files])
        cells = []
        for lag in (24, 48, 72):
            x = m[m.lag == lag]
            plain, weighted = middle(x)
            cells.append(f"{lag} h: {plain:.1f}, weighted {weighted:.1f} (place {place(weighted, s):.2f}, n {len(x)})")
        x = m[m.lag == 48].speed
        print(f"  {name:9s} tracks {'; '.join(cells)}; share slower than ridges and troughs "
              f"{(x < s['ridges and troughs']).mean():.0%}, faster than 0.75 of the way {np.mean([place(y, s) >= 0.75 for y in x]):.0%}")
    for f in out.glob("real_*_total_1.pkl"):
        print(f"  hourly {f.stem.split('_')[1]}: {middle(pd.read_pickle(f)['moves'].query('lag == 48'))} against 3-hourly "
              f"{middle(months[f.stem.split('_')[1]]['moves'].query('lag == 48'))}")


def main(what: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if what == "score":
        score(out)
        return
    if what == "zoo":
        jobs, work = [(range(i, i + 5), out / f"zoo_{i:02d}.pkl") for i in range(0, 100, 5)], zoo_batch
    else:
        jobs = [(f"2024{m:02d}", n, 3, out / f"real_2024{m:02d}_{n}_3.pkl") for n in NAMES for m in range(4, 12)]
        jobs.append(("202410", "total", 1, out / "real_202410_total_1.pkl"))
        work = month
    with ProcessPoolExecutor(5) as workers:
        list(workers.map(work, jobs))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
