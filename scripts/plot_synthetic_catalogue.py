"""Hovmöller of every catalogue scenario (first or last variant) with its truth drawn on top.

    python scripts/plot_synthetic_catalogue.py OUTDIR

Shading is v on the latitude row nearest the strongest packet; circles are truth centres where the
packet is above the detection level, crosses where it is not; dashed lines are merges and splits.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from waper.synthetic.scenarios import CATALOGUE, build, random_scene

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
scenes = [build(s, list(spec.variants)[-1] if s not in ("S34",) else None)
          for s, spec in CATALOGUE.items()]
scenes += [random_scene(seed) for seed in range(5)]
fig, axes = plt.subplots(5, 8, figsize=(30, 22), constrained_layout=True)
for ax, scene in zip(axes.flat, scenes, strict=True):
    p, v = scene.truth.packets, scene.v
    # each longitude and time shows the row with the largest |v|, so that a packet that changes
    # latitude, or two packets at different latitudes, all show
    i = np.abs(v.values).argmax(axis=1)
    hov = np.take_along_axis(v.values, i[:, None], axis=1)[:, 0]
    hours = (v.time.values - v.time.values[0]) / np.timedelta64(1, "D")
    ax.pcolormesh(v.longitude, hours, hov, cmap="RdBu_r", vmin=-40, vmax=40, shading="nearest")
    for n, (_, g) in enumerate(p.groupby("packet_id")):
        t = (g.time.values - v.time.values[0]) / np.timedelta64(1, "D")
        seen = g.detectable.values.astype(bool)
        ax.plot(g.lon_c[seen], t[seen], "o", color=f"C{n + 1}", ms=4, mec="k", mew=0.4)
        ax.plot(g.lon_c[~seen], t[~seen], "x", color=f"C{n + 1}", ms=4)
    for e in scene.truth.events.itertuples():
        if e.kind in ("merge", "split"):
            ax.axhline((e.time.to_datetime64() - v.time.values[0]) / np.timedelta64(1, "D"),
                       ls="--", color="k", lw=1)
    ax.set_title(scene.name, fontsize=10)
fig.savefig(out / "hovmoller.png", dpi=60)

fig, axes = plt.subplots(5, 8, figsize=(30, 13), constrained_layout=True)
for ax, scene in zip(axes.flat, scenes, strict=True):
    n = scene.v.sizes["time"] // 2
    snap = scene.v.isel(time=n)
    ax.pcolormesh(snap.longitude, snap.latitude, snap, cmap="RdBu_r", vmin=-40, vmax=40)
    now = scene.truth.packets[scene.truth.packets.time == snap.time.values]
    ax.plot(now.lon_c, now.lat_c, "k*", ms=9, mfc="yellow")
    crest = scene.truth.lineages[scene.truth.lineages.time == snap.time.values]
    ax.plot(crest.lon, crest.lat, "k.", ms=3)
    ax.set_title(scene.name, fontsize=10)
fig.savefig(out / "maps.png", dpi=60)
