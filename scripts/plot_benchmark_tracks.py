"""Hovmöllers of benchmark scenes with the legacy tracks drawn over the truth.

    python scripts/plot_benchmark_tracks.py OUT.png S01/default S13/sep_1.5_valley_50 ...

Shading is v on the row with the largest |v| at each longitude and time. Black lines are the true
packet centres. Coloured dots are tracker centres, one colour per track id, so a change of colour
along one black line is a fragment and one colour on two lines is a weld.
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from waper.evaluation.legacy import LegacyTracker
from waper.evaluation.metrics import score
from waper.synthetic.scenarios import build, random_scene

out, labels = sys.argv[1], sys.argv[2:]
rows = int(np.ceil(len(labels) / 4))
fig, axes = plt.subplots(rows, 4, figsize=(18, 5 * rows), constrained_layout=True, squeeze=False)
for ax in axes.flat[len(labels):]:
    ax.axis("off")
for ax, label in zip(axes.flat, labels, strict=False):
    name, variant = label.split("/")
    scene = random_scene(int(variant)) if name == "zoo" else build(name, variant)
    tracks = LegacyTracker().run(scene.v)
    m = score(scene.truth, tracks)
    v = scene.v.values
    i = np.abs(v).argmax(axis=1)
    t0 = scene.v.time.values[0]

    def day(t, t0=t0):
        return (np.asarray(t, dtype="datetime64[ns]") - t0) / np.timedelta64(1, "D")

    ax.pcolormesh(scene.v.longitude, day(scene.v.time.values),
                  np.take_along_axis(v, i[:, None], axis=1)[:, 0], cmap="RdBu_r", vmin=-60,
                  vmax=60, shading="nearest")
    for _, g in scene.truth.packets.groupby("packet_id"):
        lon = g.lon_c.to_numpy().copy()
        lon[1:][np.abs(np.diff(lon)) > 180] = np.nan
        ax.plot(lon, day(g.time), "k-", lw=1.2)
    for n, (_, g) in enumerate(tracks.steps.groupby("track_id")):
        ax.plot(g.lon, day(g.time), "o", ms=6, color=plt.cm.tab10(n % 10), mec="k", mew=0.5)
    weld = "–" if m["weld_rate"] is None else f"{m['weld_rate']:.2f}"
    ax.set_title(f"{label}\n{m['n_truth']} packets, {m['n_tracks']} tracks, recall "
                 f"{m['recall']:.2f}, weld rate {weld}", fontsize=10)
    ax.set_xlabel("longitude")
    ax.set_ylabel("days")
fig.savefig(out, dpi=75)
