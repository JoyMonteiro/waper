"""Envelopes linked by overlap: one link each, or many candidate tracks grouped at the end (after Valsangkar et al. 2019). A trial.

    PYTHONPATH=.:scripts python scripts/candidate_tracks.py check
    PYTHONPATH=.:scripts python scripts/candidate_tracks.py knee|zoo|scenes|robust|real OUTDIR [--jobs N] [--km D] [--km-raw D] [--raw]

The rule, the way D is chosen and the marks are in ``datasets/experiments/2026-12-26-candidate-tracks.md``, written before the first
run. Field, smoothing, floor and maxima are those of ``Waper.track_packets`` with the zonal envelope; only the linking differs.
"""

from __future__ import annotations

import argparse
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from waper.evaluation.legacy import default_config
from waper.evaluation.packet import PacketTracker, packet_trackset
from waper.tracking.packets import linking, tracker
from waper.tracking.packets.linking import LinkedTracks, great_circle_km

REPO = Path(__file__).resolve().parents[1]
HALF, WINDOW = 0.5, 24.0
ARMS = ("position", "single", "many")
MODE = {"arm": "position", "km": None, "window": WINDOW}
_position = linking.link


def shared(found_a, found_b, area: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shared area of every pair of envelopes, and whether it is at least half of the smaller one."""
    n, m, a, b = len(found_a), len(found_b), found_a.basin, found_b.basin
    if not n or not m:
        return np.zeros((n, m)), np.zeros((n, m), dtype=bool)
    both = (a >= 0) & (b >= 0)
    common = np.bincount(a[both] * m + b[both], weights=area[both], minlength=n * m).reshape(n, m)
    size_a = np.bincount(a[a >= 0], weights=area[a >= 0], minlength=n)
    size_b = np.bincount(b[b >= 0], weights=area[b >= 0], minlength=m)
    return common, (common > 0) & (common >= HALF * np.minimum(size_a[:, None], size_b[None]))


def table(rows, events, times, shape) -> LinkedTracks:
    steps = pd.DataFrame(rows, columns=linking.STEP_COLUMNS).sort_values(["track_id", "time"], ignore_index=True)
    steps["coasted"] = steps.coasted.astype(bool)
    return LinkedTracks(steps, pd.DataFrame(events, columns=linking.EVENT_COLUMNS), np.zeros(shape, dtype=np.int32))


def single(markers, times, lat, lon, s) -> LinkedTracks:
    """Each envelope continues the track with which it shares most area; one to one, largest shared area first."""
    times = np.asarray(times).astype("datetime64[ns]")
    hours = (times - times[0]) / np.timedelta64(1, "h")
    area = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (lat.size, lon.size))
    tracks: dict[int, dict] = {}  # ident -> last step seen, last envelope, rows
    rows, events, last = [], [], {}
    for k, found in enumerate(markers):
        alive = [i for i, t in tracks.items() if not t["over"]]
        pairs = []
        for i in alive:
            t = tracks[i]
            old = markers[t["k"]]
            common, ok = last.setdefault((t["k"], k), shared(old, found, area))
            pairs += [(common[t["j"], j], i, j) for j in np.flatnonzero(ok[t["j"]])]
        name = np.zeros(len(found), dtype=int)
        done = set()
        for _, i, j in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
            if i not in done and not name[j]:
                name[j] = i
                done.add(i)
        for j in np.flatnonzero((name == 0) & (found.persistence >= s.persistence)):
            name[j] = i = len(tracks) + 1
            parent = next((p for _, p, q in sorted(pairs, key=lambda p: -p[0]) if q == j), 0)
            tracks[i] = {"over": False}
            if k:
                events.append((times[k], "split" if parent else "genesis", i, parent))
        for j, i in enumerate(name):
            if i:
                tracks[i] |= {"k": k, "j": j, "missed": None}
                rows.append((i, times[k], found.lon[j], found.lat[j], found.value[j], found.persistence[j], False))
        for i in alive:
            t = tracks[i]
            if i not in done:
                if t["missed"] is None:
                    heir = next((name[j] for _, q, j in sorted(pairs, key=lambda p: -p[0]) if q == i and name[j]), 0)
                    t["missed"] = (times[k], heir)
                if hours[k] - hours[t["k"]] > s.max_gap_hours:
                    t["over"] = True
    for i, t in tracks.items():
        if t["missed"]:
            when, heir = t["missed"]
            events.append((when, "merge" if heir else "lysis", i, int(heir)))
    return table(rows, events, times, (times.size, lat.size, lon.size))


def candidates(arcs: list[list[np.ndarray]], first: int, length: int) -> np.ndarray:
    """Every route over ``length`` arcs from step ``first``: (route, step) envelope numbers."""
    routes = [(j,) for j in range(len(arcs[first]))]
    for k in range(first, first + length):
        routes = [(*r, int(j)) for r in routes for j in arcs[k][r[-1]]]
    return np.array(routes, dtype=int).reshape(-1, length + 1)


def groups(routes: np.ndarray, where: list[tuple], km: float) -> np.ndarray:
    """Single-link groups of routes whose root-mean-square distance over the window is at most ``km``."""
    if len(routes) < 2:
        return np.zeros(len(routes), dtype=int)
    square = np.zeros((len(routes), len(routes)))
    for step, (x, y) in enumerate(where):
        d = great_circle_km(x[:, None], y[:, None], x[None], y[None]) ** 2
        square += d[np.ix_(routes[:, step], routes[:, step])]
    apart = np.sqrt(square / len(where))
    np.fill_diagonal(apart, 0)
    return fcluster(linkage(squareform(apart, checks=False), "single"), km, "distance") - 1


def many(markers, times, lat, lon, s, km: float, window: float) -> LinkedTracks:
    """All overlaps are links, all routes over ``window`` hours candidates, near candidates one group, groups followed."""
    times = np.asarray(times).astype("datetime64[ns]")
    shape = (times.size, lat.size, lon.size)
    step = np.median(np.diff(times)) / np.timedelta64(1, "h")
    w = round(window / step)
    area = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], shape[1:])
    met = [shared(a, b, area) for a, b in pairwise(markers)]
    arcs = [[np.flatnonzero(row) for row in ok] for _, ok in met]
    arcs += [[np.empty(0, int)] * len(markers[-1])]
    where = [(m.lon, m.lat) for m in markers]
    tracks: list[dict] = []  # envelopes: step -> envelope; tail: strongest candidate of the last window
    before: list[tuple[int, set]] = []  # track number and shared pieces of the last window's groups
    for first in range(times.size - w):
        routes = candidates(arcs, first, w)
        label = groups(routes, where[first:first + w + 1], km)
        strength = sum((markers[first + i].value[routes[:, i]] for i in range(w + 1)), np.zeros(len(routes)))
        mine = [np.flatnonzero(label == g) for g in range(label.max(initial=-1) + 1)]
        head = [{tuple(routes[r, :-1]) for r in g} for g in mine]
        pairs = sorted(((len(old & new), strength[g].max(), t, i) for t, old in before
                        for i, (g, new) in enumerate(zip(mine, head, strict=True)) if old & new), key=lambda p: (-p[0], -p[1], p[2], p[3]))
        who: dict[int, int] = {}
        for _, _, t, i in pairs:
            if i not in who and t not in who.values():
                who[i] = t
        now = []
        for i, g in enumerate(mine):
            if i not in who:
                who[i] = len(tracks)
                tracks.append({"at": {}, "tail": [], "all": set()})
            t, here = tracks[who[i]], np.unique(routes[g, 0])
            t["at"][first] = int(here[np.argmax(markers[first].value[here])])
            t["all"] |= {(first, int(j)) for j in here}
            t["tail"] = [(first + n, int(j)) for n, j in enumerate(routes[g[np.argmax(strength[g])]])][1:]
            now.append((who[i], {tuple(routes[r, 1:]) for r in g}))
        before = now

    # at the end: a track must reach the starting persistence once; an envelope belongs to its oldest track
    whole = [({**dict(t["tail"]), **t["at"]}, t["all"] | set(t["tail"])) for t in tracks]
    whole = [(e, a) for e, a in whole if max(markers[k].persistence[j] for k, j in e.items()) >= s.persistence]
    taken: set[tuple[int, int]] = set()
    member: dict[tuple[int, int], int] = {}
    rows, ends = [], []
    for ident, (e, everything) in enumerate(sorted(whole, key=lambda x: (min(x[0]), -len(x[0]))), start=1):
        own = {k: j for k, j in sorted(e.items()) if (k, j) not in taken}
        if not own:
            continue
        for k, j in own.items():
            taken.add((k, j))
            m = markers[k]
            rows.append((ident, times[k], m.lon[j], m.lat[j], m.value[j], m.persistence[j], False))
        for node in everything:
            member.setdefault(node, ident)
        ends.append((ident, min(own), own[min(own)], max(own), own[max(own)]))

    def other(ident: int, k: int, area: np.ndarray, ok: np.ndarray) -> int:
        """Track of the envelope at step k that shares most area with this one; 0 if there is none."""
        near = [(area[j], member[k, j]) for j in np.flatnonzero(ok) if member.get((k, j), ident) != ident]
        return max(near)[1] if near else 0

    events = []
    for ident, a, ja, b, jb in ends:
        if a:
            parent = other(ident, a - 1, met[a - 1][0][:, ja], met[a - 1][1][:, ja])
            events.append((times[a], "split" if parent else "genesis", ident, parent))
        if b < times.size - 1:
            heir = other(ident, b + 1, met[b][0][jb], met[b][1][jb])
            events.append((times[b + 1], "merge" if heir else "lysis", ident, heir))
    return table(rows, events, times, shape)


def link(markers, times, lat, lon, settings) -> LinkedTracks:
    if MODE["arm"] == "position":
        return _position(markers, times, lat, lon, settings)
    if (np.diff(np.asarray(times)) <= np.timedelta64(0)).any():
        raise ValueError("times must increase from step to step")
    if MODE["arm"] == "single":
        return single(markers, times, lat, lon, settings)
    return many(markers, times, lat, lon, settings, MODE["km"], MODE["window"])


tracker.link = link  # only in this process and its workers


@dataclasses.dataclass(frozen=True)
class Arm:
    """One way of linking behind the benchmark's interface."""

    arm: str
    km: float | None = None
    window: float = WINDOW
    base: PacketTracker = dataclasses.field(default_factory=lambda: PacketTracker(
        dataclasses.replace(default_config(), amplitude_field="zimin_zonal")))

    def mirrored(self) -> Arm:
        return dataclasses.replace(self, base=self.base.mirrored())

    def tracks(self, v):
        MODE.update(arm=self.arm, km=self.km, window=self.window)
        return self.base.tracks(v)

    def run(self, v):
        return packet_trackset(self.tracks(v))


def raw(arm: Arm) -> Arm:
    """The same on the envelope as it is: no T21, no 24 h mean, and nearly every maximum kept."""
    c = dataclasses.replace(arm.base.waper_config, spatial_smoothing="none", smoothing_hours=0.0, marker_persistence_keep=0.5)
    return dataclasses.replace(arm, base=dataclasses.replace(arm.base, waper_config=c))


@cache  # two configs built alike are not equal, so the same objects must serve as keys
def arms(km: float, km_raw: float) -> dict[str, Arm]:
    return {a: Arm(a, km) for a in ARMS} | {"many, raw": raw(Arm("many", km_raw))}


def check() -> None:
    """Made-up blobs with known answers; no benchmark scene and no real data."""
    from waper.tracking.packets.linking import LinkSettings
    from waper.tracking.packets.markers import find_markers

    lat, lon = np.arange(87.5, 0, -2.5), np.arange(0, 360, 2.5)
    y, x = np.meshgrid(lat, lon, indexing="ij")
    times = np.datetime64("2000-01-01") + np.arange(21) * np.timedelta64(6, "h")

    def blob(where, height=30.0, wide=15.0):
        return height * np.exp(-0.5 * (((x - where + 180) % 360 - 180) / wide) ** 2 - 0.5 * ((y - 47.5) / 9) ** 2)

    def two(gap):
        return np.maximum(blob(60 - gap / 2), blob(60 + gap / 2))
    cases = {
        "one blob, 10 deg a day": ([blob(60 + 2.5 * k) for k in range(21)], "1 track"),
        "one envelope, its only peak hops 30 deg": ([blob(60 + 2.5 * k, 24, 25) + blob(60 + 2.5 * k + (15 if k % 2 else -15), 14.0, 5)
                                                     for k in range(21)], "1 track"),
        "one envelope with two lasting peaks 24 deg apart": ([np.maximum(blob(60 + 2.5 * k - 12), blob(60 + 2.5 * k + 12))
                                                              + 6 * blob(60 + 2.5 * k - 12, 1.0, 4) for k in range(21)], "2 tracks; grouped, 1"),
        "two blobs 80 deg apart": ([blob(60 + 2.5 * k) + blob(140 + 2.5 * k) for k in range(21)], "2 tracks"),
        "one blob splits into two": ([two(min(80.0, max(0, k - 6) * 8.0)) for k in range(21)], "2 tracks, 1 split"),
        "two blobs merge into one": ([two(min(80.0, max(0, 14 - k) * 8.0)) for k in range(21)], "2 tracks, 1 merge"),
        "nothing": ([blob(60, 5.0)] * 21, "0 tracks"),
    }
    for name, (field, want) in cases.items():
        found = [find_markers(f, lat, lon, floor=14, persistence=2.5) for f in field]
        print(f"{name} (want {want})")
        for arm, km in (("position", None), ("single", None), ("many", 1000.0), ("many", 2500.0)):
            MODE.update(arm=arm, km=km)
            out = link(found, times, lat, lon, LinkSettings())
            print(f"   {arm:9s}{f'{km:.0f} km' if km else '':8s} {out.steps.track_id.nunique()} tracks, {len(out.steps)} positions, {out.events.kind.value_counts().to_dict()}")


# ---------------------------------------------------------------------------------------------- runs

KMS = np.arange(0, 4001, 250)
MONTHS = [f"2024{m:02d}" for m in range(4, 12)]


def load(month: str):
    from waper.io.fields import load_v

    v = load_v(REPO / f"datasets/era5_300hPa/1deg_hourly/v300_{month}.nc", start=f"{month[:4]}-{month[4:]}-01T00", coarsen=None)
    return v.isel(time=slice(None, None, 6)).load()


def catch(v, unsmoothed: bool = False):
    """Markers of ``v``, taken from the package's own tracker."""
    held = {}

    def keep(*args):
        held["args"] = args
        return _position(*args)
    tracker.link = keep
    try:
        (raw(Arm("position")) if unsmoothed else Arm("position")).tracks(v)
    finally:
        tracker.link = link
    return held["args"]


def count(task) -> tuple[list[int], int, int]:
    month, unsmoothed = task
    args = catch(load(month), unsmoothed)
    return [many(*args, km=float(d), window=WINDOW).steps.track_id.nunique() for d in KMS], single(*args).steps.track_id.nunique(), \
        _position(*args).steps.track_id.nunique()


def knee(out: Path, jobs: int, unsmoothed: bool) -> None:
    """Number of ERA5 tracks against D. The knee is the point farthest below the line from the first to the last point."""
    with ProcessPoolExecutor(jobs) as pool:
        done = list(pool.map(count, [(m, unsmoothed) for m in MONTHS]))
    n = np.sum([d[0] for d in done], axis=0)
    x, y = KMS / KMS[-1], (n - n[-1]) / (n[0] - n[-1])
    below = 1 - x - y
    print(pd.DataFrame({"km": KMS, "tracks": n, "below line": below.round(3)}).to_string(index=False))
    print(f"single {sum(d[1] for d in done)}, position {sum(d[2] for d in done)} tracks; knee at {KMS[np.argmax(below)]} km")


def each(work, tasks: list, jobs: int, chunk: int = 1) -> dict:
    """Result of every task, by task."""
    with ProcessPoolExecutor(jobs) as workers:
        return dict(zip(tasks, workers.map(work, tasks, chunksize=chunk), strict=True))


def one_scene(task):
    from waper.evaluation.metrics import score
    from waper.synthetic.scenarios import build, random_scene

    label, arm = task
    name, variant = label.split("/")
    scene = random_scene(int(variant)) if name == "zoo" else build(name, variant)
    try:
        run = arm.mirrored() if float(scene.v.latitude.max()) < 0 else arm
        return score(scene.truth, run.run(scene.v))
    except ValueError as error:
        return {"error": str(error)}


def zoo(out: Path, jobs: int, km: float, km_raw: float) -> None:
    from waper.evaluation.metrics import pool

    tries = arms(km, km_raw) | {f"many, {d:.0f} km": Arm("many", d) for d in (km - 500, km + 500)} | {
        "many, 48 h": Arm("many", km, 48.0), "position, raw": raw(Arm("position")), "single, raw": raw(Arm("single"))} | {
        f"many, raw, {d:.0f} km": raw(Arm("many", d)) for d in (km_raw - 500, km_raw + 500)}
    done = each(one_scene, [(f"zoo/{s}", a) for a in tries.values() for s in range(100)], jobs, 5)
    got = {n: [done[f"zoo/{s}", a] for s in range(100)] for n, a in tries.items()}
    pd.to_pickle(got, out / "zoo.pkl")
    names = {"idf1": "IDF1", "track_pod": "POD", "track_far": "FAR", "fragmentation": "surplus", "n_missed": "missed",
             "weld_rate": "weld", "event_f1": "event F1", "c_g_rel_error": "speed error"}
    print(pd.DataFrame({n: {new: pool(g)[k] for k, new in names.items()} for n, g in got.items()}).T.round(3).to_string())
    rng = np.random.default_rng(0)
    draws = rng.integers(0, 100, (1000, 100))
    boot = {n: np.array([[pool([got[n][i] for i in d])[k] for k in ("idf1", "track_pod", "track_far")] for d in draws]) for n in arms(km, km_raw)}
    for a, b in (("many", "position"), ("many", "single"), ("single", "position"), ("many, raw", "position"), ("many, raw", "single")):
        d = np.percentile(boot[a] - boot[b], [2.5, 97.5], axis=0).round(3)
        print(f"{a} minus {b}, 95%: IDF1 {d[0, 0]} to {d[1, 0]}, POD {d[0, 1]} to {d[1, 1]}, FAR {d[0, 2]} to {d[1, 2]}")


def scenes(out: Path, jobs: int, km: float, km_raw: float) -> None:
    from benchmarks.bars import check as judge
    from waper.synthetic.scenarios import CATALOGUE

    labels = [f"{s}/{v}" for s, spec in CATALOGUE.items() for v in spec.variants if not v.startswith("0.25deg") and not v.endswith(("_1h", "_3h"))]
    done = each(one_scene, [(x, a) for a in arms(km, km_raw).values() for x in labels], jobs, 3)
    for n, a in arms(km, km_raw).items():
        missed, judged = [], 0
        for x in labels:
            s, v = x.split("/")
            twin = CATALOGUE[s].twins.get(v)
            verdict = judge(x, done[x, a], done.get((f"{s}/{twin}" if "/" not in str(twin) else twin, a)) if twin else None)
            judged += verdict["passed"] is not None
            if verdict["passed"] is False:
                missed.append(f"{x.removesuffix('/default')} [{', '.join(k for k, ok in verdict['parts'].items() if not ok)}]")
        print(f"{n}: {judged - len(missed)}/{judged}; missed {'; '.join(missed)}")


@dataclasses.dataclass(frozen=True)
class Lasting(Arm):
    """Post hoc: the same without tracks that last less than 24 h, stubs left by the cut at shared envelopes among them."""

    def run(self, v):
        out = super().run(v)
        g = out.steps.groupby("track_id").time
        keep = set((g.max() - g.min())[lambda d: d >= pd.Timedelta("24h")].index)
        e = out.events
        return dataclasses.replace(out, steps=out.steps[out.steps.track_id.isin(keep)],
                                   events=e[e.track_id.isin(keep) & e.other_track_id.isin(keep)])


def why(out: Path, jobs: int, km: float, km_raw: float) -> None:
    """Post hoc. How many tracks are shorter than 24 h, and the zoo without them."""
    from waper.evaluation.metrics import pool

    real = pd.read_pickle(out / "real.pkl")
    for n in arms(km, km_raw):
        d = pd.concat([(g.max() - g.min()) / pd.Timedelta("1h") for m in MONTHS for g in [real[m, n]["steps"].groupby("track_id").time]])
        print(f"ERA5 {n}: {len(d) / 8:.1f} tracks a month, below 24 h {100 * (d < 24).mean():.0f}%, a single step {100 * (d == 0).mean():.0f}%")
    tries = {n: Lasting(**{f.name: getattr(a, f.name) for f in dataclasses.fields(Arm)}) for n, a in arms(km, km_raw).items()}
    done = each(one_scene, [(f"zoo/{s}", a) for a in tries.values() for s in range(100)], jobs, 5)
    got = {n: [done[f"zoo/{s}", a] for s in range(100)] for n, a in tries.items()}
    print(pd.DataFrame({n: {k: pool(g)[k] for k in ("idf1", "track_pod", "track_far", "fragmentation", "n_missed")} for n, g in got.items()}).T.round(3).to_string())


def shaken(task):
    from benchmarks.run import _scene
    from waper.evaluation.metamorphic import run_property

    label, prop, arm = task
    return float(np.mean(list(run_property(prop, arm, _scene(label).v).values())))


def robust(out: Path, jobs: int, km: float, km_raw: float) -> None:
    from benchmarks.run import METAMORPHIC_SCENES

    done = each(shaken, [(s, p, a) for a in arms(km, km_raw).values() for p in ("M1", "M5", "M6") for s in METAMORPHIC_SCENES], jobs)
    print(pd.DataFrame({n: {p: np.mean([done[s, p, a] for s in METAMORPHIC_SCENES]) for p in ("M1", "M5", "M6")}
                        | {"worst": min(v for t, v in done.items() if t[2] == a)} for n, a in arms(km, km_raw).items()}).T.round(3).to_string())


def one_month(task):
    from energy_speed import moves

    from waper.evaluation.metamorphic import agreement
    from waper.evaluation.metrics import jump_counts

    month, arm = task
    v = load(month)
    t = arm.tracks(v)
    base = packet_trackset(t)
    back = v.isel(time=slice(None, None, -1)).assign_coords(time=v.time.values)
    turned = arm.run(back)
    turned = turned.with_steps(turned.steps.assign(time=v.time.values[0] + (v.time.values[-1] - turned.steps.time.values)))
    noisy = arm.run(v + np.random.default_rng(0).normal(scale=1.0, size=v.shape).astype(v.dtype))
    return {"steps": t.steps, "events": t.events, "moves": moves(t.steps, 48), "jumps": jump_counts(base),
                  "reversed": agreement(base, turned), "noisy": agreement(base, noisy)}


def describe(mine: list[dict]) -> dict[str, float]:
    """What the months of one linker look like together."""
    from energy_speed import middle

    life, strong, days, n = [], 0, 0.0, len(mine)
    for r in mine:
        s = r["steps"][~r["steps"].coasted].sort_values(["track_id", "time"])
        east = ((s.groupby("track_id").lon.diff() + 180) % 360 - 180).groupby(s.track_id).sum()
        g = s.groupby("track_id")
        d = (g.time.max() - g.time.min()) / pd.Timedelta("1D")
        life.append(pd.DataFrame({"days": d, "east": east}))
        days += d.sum()
        ends = r["events"][r["events"].kind == "lysis"].track_id
        strong += int((g.amplitude.last().reindex(ends) >= 20).sum())
    life = pd.concat(life)
    kept = life[(life.days >= 2) & (life.east >= 40)]
    speed = middle(pd.concat([r["moves"] for r in mine]))[1]
    return {"tracks/month": len(life) / n, "kept/month": len(kept) / n, "kept days": kept.days.mean(), "kept deg east": kept.east.mean(),
            "breaks per 100 days": 100 * strong / days, "speed": speed, "place": (speed - 7.1) / (12.0 - 7.1),
            "fast steps %": 100 * sum(r["jumps"][0] for r in mine) / sum(r["jumps"][1] for r in mine),
            "same reversed": np.mean([r["reversed"] for r in mine]), "same with noise": np.mean([r["noisy"] for r in mine])}


def real(out: Path, jobs: int, km: float, km_raw: float) -> None:
    done = each(one_month, [(m, a) for a in arms(km, km_raw).values() for m in MONTHS], jobs)
    pd.to_pickle({(m, n): done[m, a] for n, a in arms(km, km_raw).items() for m in MONTHS}, out / "real.pkl")
    print(pd.DataFrame({n: describe([done[m, a] for m in MONTHS]) for n, a in arms(km, km_raw).items()}).T.round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "knee", "zoo", "scenes", "robust", "real", "why"))
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--km", type=float)
    parser.add_argument("--km-raw", type=float)
    parser.add_argument("--raw", action="store_true", help="knee: the envelope without smoothing")
    args = parser.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 30)
    if args.what == "check":
        check()
    elif args.what == "knee":
        knee(args.out, args.jobs, args.raw)
    else:
        {"zoo": zoo, "scenes": scenes, "robust": robust, "real": real, "why": why}[args.what](args.out, args.jobs, args.km, args.km_raw)


if __name__ == "__main__":
    main()
