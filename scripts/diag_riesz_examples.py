"""Example outputs of the spherical monogenic (Riesz) envelope, beside the zonal Hilbert one.

Read-only illustration for the tracking reset plan (section 3.6). Uses SHTns.

    python scripts/diag_riesz_examples.py OUTDIR

Monogenic envelope of a field f on the unit sphere:
    f_b      = f band-passed to total wavenumber n in [N_LO, N_HI]
    chi_nm   = (f_b)_nm / sqrt(n (n + 1))
    E        = sqrt(f_b**2 + |grad chi|**2)
and the local wavevector orientation is atan2(d chi/d lat, d chi/d lon).
Zonal Hilbert envelope: per latitude, band-pass to zonal wavenumber [3, 11], |analytic signal|.

Only April 12-18 2011 is shown (already examined in the plan's probes), so the G0 windows stay
unseen.
"""
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import shtns
import xarray as xr
from scipy.ndimage import maximum_filter
from scipy.signal import hilbert

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

NLAT, NLON, LMAX = 181, 360, 42
N_LO, N_HI = 4, 24
LAT = np.linspace(90, -90, NLAT)
LON = np.arange(NLON, dtype=float)

sh = shtns.sht(LMAX, LMAX)
sh.set_grid(NLAT, NLON, shtns.sht_reg_poles | shtns.SHT_PHI_CONTIGUOUS, 1e-10)
_l = sh.l.astype(float)
BAND = ((_l >= N_LO) & (_l <= N_HI)).astype(float)
with np.errstate(divide="ignore"):
    INV = np.where(_l > 0, 1.0 / np.sqrt(_l * (_l + 1.0)), 0.0)


def monogenic(f, band=(N_LO, N_HI)):
    """Return (envelope, band-passed field, orientation in degrees, 0 = zonal wavevector)."""
    s = sh.analys(np.ascontiguousarray(f, dtype=float)) * ((_l >= band[0]) & (_l <= band[1]))
    fb = sh.synth(s)
    g_theta, g_phi = sh.synth_grad(s * INV)  # d/dtheta, (1/sin theta) d/dphi
    env = np.sqrt(fb**2 + g_theta**2 + g_phi**2)
    orient = np.degrees(np.arctan2(-g_theta, g_phi))  # theta is colatitude
    return env, fb, orient


def zonal_env(f, band=(3, 11)):
    F = np.fft.fft(f, axis=-1)
    k = np.abs(np.fft.fftfreq(f.shape[-1], d=1.0 / f.shape[-1]))
    fb = np.fft.ifft(F * ((k >= band[0]) & (k <= band[1])), axis=-1).real
    return np.abs(hilbert(fb, axis=-1))


def hemi_to_globe(f_nh):
    """NH field (90..0) to a global field by even reflection across the equator."""
    return np.concatenate([f_nh, f_nh[-2::-1]], axis=0)


# --------------------------------------------------------------------------- synthetic
def packet(alpha, phase_tilt=0.0, lon0=180.0, lat0=45.0, lam=30.0, ls=18.0, ln=7.0, a0=30.0):
    """Packet on the sphere, axis rotated alpha from zonal, in local arc-degree coordinates."""
    lat, lon = np.meshgrid(LAT, LON, indexing="ij")
    dx = (((lon - lon0 + 180) % 360) - 180) * np.cos(np.radians(lat0))
    dy = lat - lat0
    a = np.radians(alpha)
    s = dx * np.cos(a) + dy * np.sin(a)
    n = -dx * np.sin(a) + dy * np.cos(a)
    env = a0 * np.exp(-(s**2) / (2 * ls**2) - n**2 / (2 * ln**2))
    b = np.radians(alpha + phase_tilt)
    return env * np.cos(2 * np.pi / lam * (dx * np.cos(b) + dy * np.sin(b))), env


cases = [
    ("axis 0°", *packet(0)),
    ("axis 0°, phase tilt 40°", *packet(0, phase_tilt=40)),
    ("axis 30°", *packet(30)),
    ("axis 60°", *packet(60)),
]
f1, e1 = packet(0, lon0=150, ls=12)
f2, e2 = packet(50, lon0=205, lat0=55, ls=12)
cases.append(("dog-leg: zonal + 50° segment", f1 + f2, np.maximum(e1, e2)))

nh = slice(0, 91)
ext = [LON[0], LON[-1], LAT[90], LAT[0]]
fig, axes = plt.subplots(len(cases), 4, figsize=(17, 3.0 * len(cases)), constrained_layout=True)
for r, (name, f, env) in enumerate(cases):
    em, _, _ = monogenic(f)
    ez = zonal_env(f)
    panels = [
        (f, "RdBu_r", (-30, 30), f"{name}\nv (synthetic)"),
        (env, "magma", (0, 32), f"true envelope, peak {env.max():.1f}"),
        (ez, "magma", (0, 32), f"zonal Hilbert, peak {ez[nh].max():.1f}"),
        (em, "magma", (0, 32), f"monogenic (Riesz), peak {em[nh].max():.1f}"),
    ]
    for c, (data, cmap, (lo, hi), title) in enumerate(panels):
        ax = axes[r, c]
        im = ax.imshow(data[nh], extent=ext, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
        if c > 0:
            ax.contour(LON, LAT[nh], f[nh], levels=[-15, 15], colors="w", linewidths=0.5)
            ax.contour(LON, LAT[nh], env[nh], levels=[15], colors="c", linewidths=1, linestyles="--")
        ax.set_xlim(90, 270)
        ax.set_ylim(5, 88)
        ax.set_title(title, fontsize=10)
        if r == len(cases) - 1:
            fig.colorbar(im, ax=axes[:, c], orientation="horizontal", shrink=0.8, pad=0.01)
fig.suptitle("Synthetic packets: envelopes (m/s). White: v = ±15. Cyan dashed: true envelope = 15",
             fontsize=12)
fig.savefig(OUT / "1_synthetic.png", dpi=110)
plt.close(fig)
print("wrote 1_synthetic.png")

# --------------------------------------------------------------------------- real data
ds = xr.open_dataset("datasets/forecast_bust_hourly.nc")
v = ds["v"].squeeze(drop=True).sel(valid_time=slice("2011-04-12", "2011-04-18T23"))
v = v.assign_coords(longitude=v.longitude % 360).sortby("longitude")
# 1-degree area average (5x5 at 0.25 deg, centred), then pick the 1-degree points
v = v.rolling(latitude=5, longitude=5, center=True, min_periods=1).mean()
v = v.sel(latitude=LAT[:91], longitude=LON).load()
times = v.valid_time.values
V = v.values.astype(float)
nt = len(times)
print(f"loaded {nt} hourly steps")

EM = np.empty_like(V)
EZ = np.empty_like(V)
OR = np.empty_like(V)
for t in range(nt):
    em, _, orient = monogenic(hemi_to_globe(V[t]))
    EM[t], OR[t] = em[:91], orient[:91]
    EZ[t] = zonal_env(V[t])

# maps at three times
show = [np.datetime64(s) for s in ("2011-04-12T12", "2011-04-14T12", "2011-04-16T12")]
proj = ccrs.NorthPolarStereo(central_longitude=-30)
pc = ccrs.PlateCarree()
fig, axes = plt.subplots(3, 3, figsize=(16, 16), subplot_kw={"projection": proj},
                         constrained_layout=True)
lon_c = np.append(LON, 360.0)
_th = np.linspace(0, 2 * np.pi, 200)
CIRCLE = __import__("matplotlib.path", fromlist=["Path"]).Path(
    np.c_[np.sin(_th), np.cos(_th)] * 0.5 + 0.5)


def cyc(a):
    return np.concatenate([a, a[:, :1]], axis=1)


step = (slice(2, 91, 5), slice(0, 360, 6))
for r, when in enumerate(show):
    t = int(np.argmin(np.abs(times - when)))
    for c, (data, cmap, lo, hi, title) in enumerate([
        (V[t], "RdBu_r", -50, 50, "v (m/s)"),
        (EZ[t], "magma", 0, 45, "zonal Hilbert envelope"),
        (EM[t], "magma", 0, 45, "monogenic envelope + local wavevector"),
    ]):
        ax = axes[r, c]
        ax.set_extent([-180, 180, 20, 90], pc)
        ax.set_boundary(CIRCLE, transform=ax.transAxes)
        ax.coastlines(lw=0.4, color="0.5")
        im = ax.pcolormesh(lon_c, LAT[:91], cyc(data), cmap=cmap, vmin=lo, vmax=hi,
                           transform=pc, shading="auto")
        if c > 0:
            ax.contour(lon_c, LAT[:91], cyc(V[t]), levels=[-25, 25], colors="w",
                       linewidths=0.5, transform=pc)
        if c == 2:
            la, lo_ = np.meshgrid(LAT[step[0]], LON[step[1]], indexing="ij")
            ok = EM[t][step] > 20
            th = np.radians(OR[t][step])
            ax.quiver(lo_[ok], la[ok], np.cos(th)[ok], np.sin(th)[ok], transform=pc,
                      headwidth=0, headlength=0, headaxislength=0, pivot="middle",
                      color="cyan", scale=40, width=0.002)
        ax.set_title(f"{str(times[t])[:13]}Z  {title}", fontsize=10)
        if r == 2:
            fig.colorbar(im, ax=axes[:, c], orientation="horizontal", shrink=0.8, pad=0.01)
fig.suptitle("April 2011, 300 hPa: white contours v = ±25 m/s; cyan bars: monogenic wavevector "
             "orientation where E > 20", fontsize=12)
fig.savefig(OUT / "2_maps.png", dpi=100)
plt.close(fig)
print("wrote 2_maps.png")

# Hovmoller, 35-65N cos-weighted mean
band = (LAT[:91] >= 35) & (LAT[:91] <= 65)
w = np.cos(np.radians(LAT[:91][band]))[None, :, None]


def hov(a):
    return (a[:, band] * w).sum(1) / w.sum()


hours = (times - times[0]) / np.timedelta64(1, "h")
fig, axes = plt.subplots(1, 3, figsize=(17, 8), sharey=True, constrained_layout=True)
for ax, (data, cmap, lo, hi, title) in zip(axes, [
    (hov(V), "RdBu_r", -25, 25, "v, 35–65°N mean"),
    (hov(EZ), "magma", 0, 30, "zonal Hilbert envelope, 35–65°N mean"),
    (hov(EM), "magma", 0, 30, "monogenic envelope, 35–65°N mean"),
], strict=True):
    im = ax.pcolormesh(LON, hours, data, cmap=cmap, vmin=lo, vmax=hi, shading="auto")
    fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("longitude (°E)")
axes[0].set_ylabel("hours since 2011-04-12 00Z")
fig.savefig(OUT / "3_hovmoller.png", dpi=100)
plt.close(fig)
print("wrote 3_hovmoller.png")

# envelope / |v| at strong extrema, 25-75N
a = np.abs(V)
lat_ok = ((LAT[:91] >= 25) & (LAT[:91] <= 75))[None, :, None]
pk = (a == maximum_filter(a, size=(1, 9, 13), mode=("nearest", "nearest", "wrap"))) & (a >= 20) \
    & lat_ok
pk[np.arange(nt) % 6 != 0] = False  # 6-hourly, as in the plan's probe
rz, rm = EZ[pk] / a[pk], EM[pk] / a[pk]
fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
bins = np.linspace(0, 1.6, 33)
ax.hist(rz, bins, histtype="step", lw=2, label=f"zonal Hilbert: {np.mean(rz < 0.5):.1%} below 0.5")
ax.hist(rm, bins, histtype="step", lw=2, label=f"monogenic: {np.mean(rm < 0.5):.1%} below 0.5")
ax.axvline(0.5, color="0.5", ls=":")
ax.set_xlabel("envelope / |v| at the extremum")
ax.set_ylabel("count")
ax.set_title(f"{pk.sum()} extrema with |v| ≥ 20 m/s, 25–75°N, 6-hourly, Apr 12–18 2011")
ax.legend()
fig.savefig(OUT / "4_ratio.png", dpi=110)
plt.close(fig)
print(f"wrote 4_ratio.png  n={pk.sum()}  zonal<0.5 {np.mean(rz < 0.5):.3f}  mono<0.5 "
      f"{np.mean(rm < 0.5):.3f}  median zonal {np.median(rz):.2f} mono {np.median(rm):.2f}")

# band-width comparison: Hovmoller of the monogenic envelope for three total-wavenumber bands
bands = [(4, 24), (4, 15), (6, 12)]
fig, axes = plt.subplots(1, 4, figsize=(21, 8), sharey=True, constrained_layout=True)
for ax, b in zip(axes[1:], bands, strict=True):
    E = np.stack([monogenic(hemi_to_globe(V[t]), band=b)[0][:91] for t in range(nt)])
    im = ax.pcolormesh(LON, hours, hov(E), cmap="magma", vmin=0, vmax=30, shading="auto")
    ax.contour(LON, hours, hov(V), levels=[-12, 12], colors="c", linewidths=0.5)
    ax.set_title(f"monogenic, n = {b[0]}–{b[1]}  (peak {hov(E).max():.0f})")
    ax.set_xlabel("longitude (°E)")
    fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.04)
im = axes[0].pcolormesh(LON, hours, hov(EZ), cmap="magma", vmin=0, vmax=30, shading="auto")
axes[0].contour(LON, hours, hov(V), levels=[-12, 12], colors="c", linewidths=0.5)
axes[0].set_title("zonal Hilbert, k = 3–11")
axes[0].set_ylabel("hours since 2011-04-12 00Z")
axes[0].set_xlabel("longitude (°E)")
fig.colorbar(im, ax=axes[0], orientation="horizontal", pad=0.04)
fig.suptitle("35–65°N mean envelope; cyan: v = ±12 m/s (phase lines)")
fig.savefig(OUT / "5_bands.png", dpi=90)
plt.close(fig)
print("wrote 5_bands.png")
