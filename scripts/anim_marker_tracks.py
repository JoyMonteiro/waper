"""Hourly animation of the Task 0.3 marker tracks, PlateCarree, both amplitude fields.

The daily polar-stereo maps of ``fig_marker_tracks.py`` sit 24 h apart, while a marker moves
about 1 degree an hour, so a hop between two maxima falls between frames. This script draws
every hour of 2011-04-12T00 .. 04-18T23 (the development window only):

  top half      monogenic: map (E shaded, v contoured, markers; tracks >= 24 h keep their
                whole path, dashed once ended; shorter ones a 24 h tail), then a
                latitude-time strip of every track lasting >= 24 h, cursor at the frame time
  bottom half   zonal: the same

v is given the same 24 h running mean as E (no spatial smoothing), so the contours and the
shading change on the same time scale. Track colours are fixed per track id, and the map
seam is put at the longitude crossed by the fewest long tracks.

Writes OUTDIR/frames/fNNN.png, OUTDIR/tracks.mp4 (needs ffmpeg) and OUTDIR/index.html, a
viewer with a slider, play/pause and arrow keys.

    python scripts/anim_marker_tracks.py datasets/forecast_bust_hourly.nc \
        datasets/figures/2026-12-12-envelope-marker-probe/tracks.csv OUTDIR
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from probe_envelope_markers import FIELDS, LAT_NH, LON, amplitude, load_nh, smooth
from scipy.ndimage import uniform_filter1d

PC = ccrs.PlateCarree()
GEO = ccrs.Geodetic()
COLORS = plt.get_cmap("tab10").colors
LAT_LO, LAT_HI = 15.0, 80.0
MIN_LONG_H = 24
TAIL_H = 24


def choose_seam(tracks: pd.DataFrame) -> float:
    """Longitude in 150..290E (Pacific to North America, so Eurasia and the Atlantic stay
    whole) with the fewest long-track points within 6 degrees of it."""
    lens = tracks.groupby(["field", "track"]).size()
    long_ids = lens[lens >= MIN_LONG_H].index
    pts = tracks.set_index(["field", "track"]).loc[long_ids].lon.values.astype(float)
    cands = np.arange(150, 291)
    cost = [np.sum(np.abs((pts - s + 180) % 360 - 180) <= 6) for s in cands]
    return float(cands[int(np.argmin(cost))])


def assign_colours(g: pd.DataFrame) -> dict[int, tuple[float, float, float]]:
    """Greedy interval colouring: tracks alive within 24 h of each other get different
    colours, so concurrent tracks are never confused (ids are printed beside them anyway)."""
    span = g.groupby("track").time.agg(["min", "max"]).sort_values("min")
    pad = np.timedelta64(24, "h")
    out: dict[int, tuple[float, float, float]] = {}
    busy_until = [np.datetime64("1900-01-01")] * len(COLORS)
    for k, r in span.iterrows():
        free = [c for c in range(len(COLORS)) if busy_until[c] < r["min"].to_datetime64() - pad]
        c = min(free or range(len(COLORS)), key=lambda c: busy_until[c])
        busy_until[c] = r["max"].to_datetime64()
        out[int(k)] = COLORS[c]
    return out


def draw_map(ax, E_t, V_t, g: pd.DataFrame, t, field: str, cmap: dict) -> None:
    lon_c = np.append(LON, 360.0)
    e_c = np.concatenate([E_t, E_t[:, :1]], axis=1)
    v_c = np.concatenate([V_t, V_t[:, :1]], axis=1)
    ax.pcolormesh(lon_c, LAT_NH, e_c, cmap="magma", vmin=0, vmax=45, transform=PC,
                  shading="auto", rasterized=True)
    ax.contour(lon_c, LAT_NH, v_c, levels=[-10, 10], colors=["#7fbfff", "w"],
               linewidths=0.8, transform=PC)
    ax.coastlines(lw=0.5, color="0.75")
    gl = ax.gridlines(draw_labels=["left", "bottom"], xlocs=range(-180, 181, 30),
                      ylocs=range(20, 81, 20), lw=0.3, color="0.6", alpha=0.6)
    gl.xlabel_style = gl.ylabel_style = {"size": 7}
    ax.set_extent([-180, 180, LAT_LO, LAT_HI], ax.projection)
    # Long tracks persist: the whole path so far, and after a track ends its path stays,
    # dashed and faded, with an x at its last position.
    for k, tr in g[(g.n >= MIN_LONG_H) & (g.time <= t)].groupby("track"):
        col = cmap[int(k)]
        alive = g[g.track == k].time.values[-1] >= t
        if alive:
            ax.plot(tr.lon.values, tr.lat.values, "-", color=col, lw=2.2, transform=GEO)
        else:
            ax.plot(tr.lon.values, tr.lat.values, "--", color=col, lw=1.3, alpha=0.6,
                    transform=GEO)
            ax.plot(tr.lon.values[-1], tr.lat.values[-1], "x", color=col, ms=7, mew=2,
                    alpha=0.8, transform=PC)
            ax.text(tr.lon.values[-1] + 1.5, tr.lat.values[-1] - 3, str(k), color=col,
                    fontsize=7, alpha=0.8, transform=PC, clip_on=True)
    now = g[g.time == t]
    for r in now.itertuples():
        long_track = r.n >= MIN_LONG_H
        col = cmap[r.track]
        if not long_track:
            tail = g[(g.track == r.track) & (g.time <= t)
                     & (g.time > t - np.timedelta64(TAIL_H, "h"))]
            if len(tail) > 1:
                ax.plot(tail.lon.values, tail.lat.values, "-", color=col, lw=1, transform=GEO)
        ax.plot(r.lon, r.lat, "o", ms=8 if long_track else 5, mfc=col if long_track else "none",
                mec=col if not long_track else "k", mew=1.2, transform=PC)
        ax.text(r.lon + 1.5, r.lat + 1.5, str(r.track), color=col, fontsize=9,
                fontweight="bold", transform=PC, clip_on=True)
    ax.set_title(f"{field}: E shaded (0-45 m/s); 24 h mean v = +10 white / -10 blue; "
                 f"tracks >= {MIN_LONG_H} h: full path (dashed + x once ended); "
                 f"shorter: hollow, {TAIL_H} h tail",
                 fontsize=9, loc="left")


def draw_strip(ax, g: pd.DataFrame, t, t0, cmap: dict) -> None:
    hrs = lambda x: (x - t0) / np.timedelta64(1, "h")  # noqa: E731
    for k, tr in g[g.n >= MIN_LONG_H].groupby("track"):
        h = hrs(tr.time.values)
        col = cmap[int(k)]
        ax.plot(h, tr.lat.values, "-", color=col, lw=0.8, alpha=0.15)
        past = tr.time.values <= t
        ax.plot(h[past], tr.lat.values[past], "-", color=col, lw=2)
        if past.any() and tr.time.values[past][-1] > t - np.timedelta64(TAIL_H, "h"):
            ax.text(h[past][-1] + 0.5, tr.lat.values[past][-1], str(k), color=col, fontsize=7,
                    fontweight="bold", va="center")
    ax.axvline(hrs(t), color="k", lw=1)
    ax.set_xlim(0, 168)
    ax.set_ylim(20, 76)
    ax.set_xticks(range(0, 169, 24))
    ax.set_xticklabels([f"Apr {12 + d}" for d in range(8)], fontsize=7)
    ax.set_yticks([20, 40, 60, 75])
    ax.tick_params(labelsize=7)
    ax.set_ylabel("track lat (N)", fontsize=7)
    ax.grid(lw=0.3, alpha=0.5)


def write_viewer(out: Path, n: int, times) -> None:
    labels = [str(t)[:13].replace("T", " ") + "Z" for t in times]
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Task 0.3 marker tracks, hourly</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 12px; background: #f6f6f6; }}
#bar {{ display: flex; gap: 10px; align-items: center; margin-bottom: 8px; }}
#s {{ flex: 1; }} img {{ max-width: 100%; display: block; background: #fff; }}
button, select {{ font-size: 14px; }} #lab {{ font-variant-numeric: tabular-nums; }}
</style></head><body>
<div id="bar">
 <button id="prev">&#9664;</button><button id="play">Play</button><button id="next">&#9654;</button>
 <select id="fps"><option>2</option><option selected>6</option><option>12</option></select> fps
 <input type="range" id="s" min="0" max="{n - 1}" value="0">
 <span id="lab"></span>
</div>
<img id="im" src="frames/f000.png">
<p>Keys: left/right one hour, shift+left/right one day, space play/pause.</p>
<script>
const N = {n}, L = {labels!r};
const s = document.getElementById('s'), im = document.getElementById('im');
const lab = document.getElementById('lab'), play = document.getElementById('play');
const cache = [];
for (let i = 0; i < N; i++) {{ const x = new Image(); x.src = 'frames/f' + String(i).padStart(3, '0') + '.png'; cache.push(x); }}
function show(i) {{ i = (i + N) % N; s.value = i; im.src = cache[i].src; lab.textContent = L[i] + '  (' + i + ' h)'; }}
let timer = null;
function toggle() {{
  if (timer) {{ clearInterval(timer); timer = null; play.textContent = 'Play'; return; }}
  play.textContent = 'Pause';
  timer = setInterval(() => show(+s.value + 1), 1000 / +document.getElementById('fps').value);
}}
s.oninput = () => show(+s.value);
play.onclick = toggle;
document.getElementById('prev').onclick = () => show(+s.value - 1);
document.getElementById('next').onclick = () => show(+s.value + 1);
document.getElementById('fps').onchange = () => {{ if (timer) {{ toggle(); toggle(); }} }};
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowLeft') show(+s.value - (e.shiftKey ? 24 : 1));
  else if (e.key === 'ArrowRight') show(+s.value + (e.shiftKey ? 24 : 1));
  else if (e.key === ' ') {{ e.preventDefault(); toggle(); }}
}});
show(0);
</script></body></html>
"""
    (out / "index.html").write_text(html)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("tracks")
    ap.add_argument("out")
    ap.add_argument("--setting", default="plan_h5_f14")
    ap.add_argument("--dpi", type=int, default=80)
    ap.add_argument("--only", type=int, nargs="*", help="render just these frame indices")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)

    tracks = pd.read_csv(args.tracks, parse_dates=["time"])
    tracks = tracks[tracks.setting == args.setting].copy()
    tracks["time"] = tracks.time.values.astype("datetime64[ns]")
    tracks["n"] = tracks.groupby(["field", "track"]).time.transform("size")
    seam = choose_seam(tracks)
    proj = ccrs.PlateCarree(central_longitude=(seam + 180) % 360)
    print(f"map seam at {seam:.0f}E")

    da = load_nh(args.data, "2011-04-12T00", "2011-04-18T23", method="block")
    times = da.time.values
    V = da.values.astype(float)
    E = {f: smooth(amplitude(V, f), "t21") for f in FIELDS}
    V24 = uniform_filter1d(V, size=24, axis=0, mode="nearest")  # same time smoothing as E

    groups = {f: tracks[tracks.field == f] for f in FIELDS}
    cmaps = {f: assign_colours(groups[f]) for f in FIELDS}
    for i, t in enumerate(times):
        if args.only and i not in args.only:
            continue
        fig = plt.figure(figsize=(15, 9.6))
        gs = fig.add_gridspec(4, 1, height_ratios=[2.7, 1, 2.7, 1], hspace=0.3,
                              left=0.05, right=0.97, top=0.93, bottom=0.04)
        for row, field in enumerate(FIELDS):
            ax_m = fig.add_subplot(gs[2 * row], projection=proj)
            draw_map(ax_m, E[field][i], V24[i], groups[field], t, field, cmaps[field])
            draw_strip(fig.add_subplot(gs[2 * row + 1]), groups[field], t, times[0],
                       cmaps[field])
        fig.suptitle(f"{str(t)[:13].replace('T', ' ')}Z   (hour {i} of {len(times) - 1})   "
                     f"setting {args.setting}, Task 0.2 rung R5", fontsize=12)
        fig.savefig(out / "frames" / f"f{i:03d}.png", dpi=args.dpi)
        plt.close(fig)
        if i % 24 == 0:
            print("frame", i, flush=True)

    if args.only:
        return
    write_viewer(out, len(times), times)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "6", "-i",
                        str(out / "frames" / "f%03d.png"), "-vf",
                        "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v",
                        "libx264", "-crf", "20", str(out / "tracks.mp4")], check=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
