"""Weight v by cos(latitude) before the amplitude is computed?

    PYTHONPATH=.:scripts python scripts/probe_cosine_weight.py --part pole|april|scenes|zoo [--out DIR]

v is replaced by v (cos(lat) / cos(45))^p, p = 0 (as now), 1/2 (the energy per degree of latitude goes
as the square of it) or 1 (v cos(lat) is smooth across the pole; v, a vector component, is not).
"total, divided back" is p = 1 with the amplitude divided by the same factor (that of 80N beyond 80N)
before the smoothing: the pole is treated properly and no latitude is favoured. It was added after
seeing the other runs. Everything after that is ``Waper.track_packets`` with its defaults. The division by cos(45) was fixed
before the first run: it leaves the 14 m/s floor and the 5 m/s persistence as they are at 45N, so that at
p = 1 the floor is worth 28 m/s of v at 69N and 11 m/s at 25N. Development data only. Trials.

  pole   : v = 40 cos(lon) at all latitudes, a solid rotation about an axis in the equator: flow
           across the pole that holds no wave. The largest amplitude each field makes of it.
  april  : 12-18 April 2011. Markers by latitude; which packets of the unweighted total band (tracks
           of 24 h or more, ``compare_fields_april.py``) each run follows; packets each run adds.
  scenes : the judged scenes against their bars.
  zoo    : seeds 0-99, pooled, and the share of packets found by latitude.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import probe_hybrid_band as hybrid
from compare_fields_april import hourly, load, tilt_of
from compare_fields_april import packets as fates
from probe_amplitude_ripple import default_config, field_of

from waper.evaluation.matching import match, scored_rows
from waper.evaluation.metrics import pool, score
from waper.evaluation.packet import PacketTracker
from waper.synthetic.scenarios import random_scene
from waper.tracking.packets import amplitude
from waper.tracking.packets.tracker import track_packets


@dataclasses.dataclass(frozen=True)
class Weighted:
    field: object
    power: float
    back: bool = False

    def compute(self, v):
        w = (np.cos(np.deg2rad(v.latitude.values)) / np.cos(np.pi / 4)).clip(0) ** self.power
        e = self.field.compute(v.copy(data=v.values * w[:, None]))
        least = np.cos(np.deg2rad(80)) / np.cos(np.pi / 4)
        return e.copy(data=e.values / np.maximum(w, least)[:, None]) if self.back else e


PLAIN = {"zonal": amplitude.ZiminZonal(), "total": hybrid.Hybrid(4, 24),
         "monogenic": amplitude.Monogenic()}
FIELDS = {f"{n}{s}": Weighted(f, p) for n, f in PLAIN.items()
          for s, p in (("", 0.0), (" x sqrt(cos)", 0.5), (" x cos", 1.0))
          if not (n == "monogenic" and p == 0.5)}
FIELDS["total, divided back"] = Weighted(PLAIN["total"], 1.0, back=True)
hybrid.FIELDS.clear()  # at import, so that the workers have them too
hybrid.FIELDS.update(FIELDS)


def config(name: str):
    return dataclasses.replace(default_config(), amplitude_field=f"trial:{name}")


def pole_table() -> pd.DataFrame:
    lat = np.arange(89.5, -90, -1.0)
    v = field_of(np.broadcast_to(40 * np.cos(np.deg2rad(np.arange(360.0))), (180, 360)), lat)
    out = {n: f.compute(v)[0].max("longitude") for n, f in FIELDS.items()}
    return pd.DataFrame({n: {f"{x}N": round(float(e.sel(latitude=x + 0.5)), 1)
                             for x in (45, 60, 70, 75, 80, 85)} for n, e in out.items()}).T


def april_run(name: str):
    return track_packets(load(), config(name))


def april(out: Path) -> None:
    v = load()
    with ProcessPoolExecutor(4) as workers:
        tracks = dict(zip(FIELDS, workers.map(april_run, FIELDS), strict=True))
    pd.to_pickle(tracks, out / ("tracks.pkl" if "zonal x cos" in tracks else "tracks_part.pkl"))
    tilt = tilt_of(v)
    bands = [20, 30, 45, 60, 70, 76]
    edge = np.sin(np.deg2rad([20, 30, 45, 60, 70, 75]))
    share = {"area of 20-75N": np.diff(edge) / (edge[-1] - edge[0])}
    ours, new, follow = {}, {}, {}
    reference = tracks["total"]
    for n, t in tracks.items():
        s = t.steps[~t.steps.coasted]
        share[f"{n} ({len(s)} h)"] = np.histogram(s.lat, bands)[0] / len(s)
        rows = hourly(reference, t, v, tilt, 1500)
        p = fates(rows).set_index("track")
        follow[n], ours[n] = p.followed, p.fate
        back = fates(hourly(t, reference, v, tilt, 1500))
        lost = back[back.fate == "lost"]
        new[n] = {"packets of 24 h or more": len(back), "median lat": back.lat.median(),
                  "at 45N or south": (back.lat <= 45).sum(), "north of 60N": (back.lat > 60).sum(),
                  "not in unweighted total": len(lost), "where": "; ".join(
                      f"{a} to {b}, {h:.0f} h" for a, b, h in zip(
                          lost["from"], lost.to, lost.hours, strict=True))}
    pd.set_option("display.max_colwidth", 200)
    print("share of marker hours by latitude\n", pd.DataFrame(
        share, index=[f"{a}-{b}N" for a, b in itertools.pairwise(bands)]
    ).T.round(2).to_string())
    print("\nshare of the hours of each packet of the unweighted total band that is followed\n",
          pd.DataFrame(follow).assign(lat=p.lat).sort_values("lat").to_string())
    print("\nfates\n", pd.DataFrame({n: f.value_counts() for n, f in ours.items()}
                                    ).fillna(0).astype(int).T.to_string())
    print("\npackets of each run\n", pd.DataFrame(new).T.to_string())
    if "zonal x cos" in tracks:
        figure(tracks, out / "tracks.png")


def figure(tracks, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [("zonal", "zonal x cos"), ("total", "total x cos")]
    fig, axes = plt.subplots(2, 2, figsize=(16, 7.4), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, n in zip(axes.flat, [x for pair in names for x in pair], strict=True):
        s = tracks[n].steps[~tracks[n].steps.coasted]
        long = s.groupby("track_id").time.transform(lambda x: x.max() - x.min())
        s = s[long >= pd.Timedelta("24h")]
        hours = (s.time - s.time.min()) / pd.Timedelta("1D") + 12
        im = ax.scatter(s.lon, s.lat, c=hours, s=14, cmap="viridis", vmin=12, vmax=19, lw=0)
        first = s.sort_values("time").groupby("track_id").first()
        ax.plot(first.lon, first.lat, "o", ms=9, mfc="none", mec="#0b0b0b", mew=1.2)
        ax.set(xlim=(0, 360), ylim=(18, 78),
               title=f"{n.replace('zonal', 'Zonal').replace('total', 'Total band').replace(' x cos', ', v weighted by cos(latitude)')}: {len(first)} packets of 24 h or more")
        ax.axhline(45, color="#c3c2b7", lw=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("latitude (°N)")
    for ax in axes[1]:
        ax.set_xlabel("longitude (°E); rings mark the start of a track")
    fig.colorbar(im, ax=axes, shrink=0.6, label="day of April 2011")
    fig.savefig(path, dpi=90)


def zoo_run(task):
    seed, name = task
    scene = random_scene(seed)
    out = PacketTracker(config(name)).run(scene.v)
    truth = scene.truth.packets[scored_rows(scene.truth)].groupby("packet_id")
    pairs = match(scene.truth, out).pairs
    best = pairs[pairs.scored].groupby(["packet_id", "track_id"]).size().groupby("packet_id").max()
    found = (best / truth.size()).reindex(truth.size().index).fillna(0.0) >= 0.5
    return name, score(scene.truth, out), list(zip(truth.lat_c.median(), found, strict=True))


def zoo_table(jobs: int) -> pd.DataFrame:
    with ProcessPoolExecutor(jobs) as workers:
        done = list(workers.map(zoo_run, [(s, n) for n in FIELDS for s in range(100)],
                                chunksize=5))
    rows = []
    for n in FIELDS:
        z = pool(s for m, s, _ in done if m == n)
        found = pd.DataFrame([x for m, _, f in done if m == n for x in f], columns=["lat", "found"])
        by = found.groupby(pd.cut(found.lat, [30, 40, 50, 60, 70])).found
        rows.append({"field": n, "idf1": z["idf1"], "pod": z["track_pod"], "far": z["track_far"],
                     "surplus": z["fragmentation"], "weld": z["weld_rate"],
                     **{f"found {i.left:.0f}-{i.right:.0f}N ({len(g)})": g.mean() for i, g in by}})
    return pd.DataFrame(rows).set_index("field").round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("pole", "april", "scenes", "zoo"), required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", nargs="+", help="names of the runs to make; default all")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    for name in set(FIELDS) - set(args.only or FIELDS):
        del FIELDS[name], hybrid.FIELDS[name]
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 400)
    if args.part == "april":
        args.out.mkdir(parents=True, exist_ok=True)
        april(args.out)
    else:
        print({"pole": pole_table, "scenes": lambda: hybrid.scenes_table(args.jobs),
               "zoo": lambda: zoo_table(args.jobs)}[args.part]().to_string())


if __name__ == "__main__":
    main()
