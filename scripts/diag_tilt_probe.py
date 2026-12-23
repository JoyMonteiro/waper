"""Throwaway probe: how badly does a zonal Hilbert envelope mis-measure a packet whose
axis / wavevector is not zonal, and does an orientation-free (monogenic / Riesz)
envelope fix it?

Part 1: synthetic packets on a plane, axis rotated by alpha from zonal.
Part 2: April 2011 real data. At strong |v| extrema compare envelope / |v| against the
        local wavevector angle, for the zonal and the spherical monogenic envelope.
"""
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.signal import hilbert

# ---------------------------------------------------------------- part 1: plane
nx, ny = 360, 121                      # 1 degree, x periodic, y = 0..120 (padded band)
x = np.arange(nx)[None, :].astype(float)
y = np.arange(ny)[:, None].astype(float)


def packet(alpha_deg, phase_tilt_deg=0.0, lam=45.0, Ls=40.0, Ln=9.0, A0=30.0):
    """Packet whose AXIS is rotated alpha from zonal (wavevector along the axis).
    phase_tilt rotates the wavevector only, leaving the envelope axis zonal."""
    a = np.radians(alpha_deg)
    dx = ((x - 180 + 180) % 360) - 180
    dy = y - 60
    s = dx * np.cos(a) + dy * np.sin(a)
    n = -dx * np.sin(a) + dy * np.cos(a)
    env = A0 * np.exp(-s**2 / (2 * Ls**2)) * np.exp(-n**2 / (2 * Ln**2))
    b = np.radians(alpha_deg + phase_tilt_deg)
    K = 2 * np.pi / lam
    return env * np.cos(K * (dx * np.cos(b) + dy * np.sin(b))), env


def zonal_env(f, band=(3, 11)):
    F = np.fft.fft(f, axis=-1)
    k = np.abs(np.fft.fftfreq(f.shape[-1], d=1.0 / f.shape[-1]))
    return np.abs(hilbert(np.fft.ifft(F * ((k >= band[0]) & (k <= band[1])), axis=-1).real, axis=-1))


def monogenic_plane(f, band=(3, 11)):
    ny_, nx_ = f.shape
    F = np.fft.fft2(f)
    kx = np.fft.fftfreq(nx_, d=1.0 / nx_)[None, :]                 # cycles per 360 deg
    ky = np.fft.fftfreq(ny_, d=1.0 / ny_)[:, None] * (360.0 / ny_)  # same units
    kk = np.hypot(kx, ky)
    keep = (kk >= band[0]) & (kk <= band[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = np.where(kk > 0, -1j * kx / kk, 0)
        r2 = np.where(kk > 0, -1j * ky / kk, 0)
    fb = np.fft.ifft2(F * keep).real
    g1 = np.fft.ifft2(F * keep * r1).real
    g2 = np.fft.ifft2(F * keep * r2).real
    return np.sqrt(fb**2 + g1**2 + g2**2)


def n_maxima(E, frac=0.35):
    """Count well-separated local maxima above frac*max after light smoothing."""
    Es = gaussian_filter(E, sigma=(3, 6), mode=("nearest", "wrap"))
    pk = (Es == maximum_filter(Es, size=(15, 31), mode=("nearest", "wrap"))) & (Es > frac * Es.max())
    return int(pk.sum())


print("PART 1  synthetic, wavelength 45 deg, true peak 30")
print(f"{'case':28s} {'zonal peak':>10s} {'corr':>6s} {'nmax':>5s} | {'mono peak':>10s} {'corr':>6s} {'nmax':>5s}")
for label, alpha, ptilt in [("axis 0", 0, 0), ("axis 15", 15, 0), ("axis 30", 30, 0), ("axis 45", 45, 0),
                            ("axis 60", 60, 0), ("axis 0, phase tilt 30", 0, 30),
                            ("axis 0, phase tilt 50", 0, 50)]:
    f, env = packet(alpha, ptilt)
    ez, em = zonal_env(f), monogenic_plane(f)
    cz = np.corrcoef(ez.ravel(), env.ravel())[0, 1]
    cm = np.corrcoef(em.ravel(), env.ravel())[0, 1]
    print(f"{label:28s} {ez.max():10.1f} {cz:6.2f} {n_maxima(ez):5d} | {em.max():10.1f} {cm:6.2f} {n_maxima(em):5d}")

# two-segment "dog-leg" packet: zonal segment joined to a 50-degree tilted segment
f1, e1 = packet(0, Ls=25.0)
f2, e2 = packet(50, Ls=25.0)
shift = 45
f = np.roll(f1, -shift // 2, axis=1) + np.roll(np.roll(f2, shift // 2, axis=1), 14, axis=0)
env = np.maximum(np.roll(e1, -shift // 2, axis=1), np.roll(np.roll(e2, shift // 2, axis=1), 14, axis=0))
ez, em = zonal_env(f), monogenic_plane(f)
i2 = np.unravel_index(np.argmax(np.roll(np.roll(e2, shift // 2, axis=1), 14, axis=0)), f.shape)
i1 = np.unravel_index(np.argmax(np.roll(e1, -shift // 2, axis=1)), f.shape)
print(f"dog-leg: envelope at zonal-segment centre  zonal {ez[i1]:.1f}  mono {em[i1]:.1f}  (true 30)")
print(f"dog-leg: envelope at tilted-segment centre zonal {ez[i2]:.1f}  mono {em[i2]:.1f}  (true 30)")

# ---------------------------------------------------------------- part 2: real data
if len(sys.argv) > 1:
    import spharm
    import xarray as xr

    ds = xr.open_dataset(sys.argv[1])
    v = ds["v"].squeeze(drop=True).sel(valid_time=slice("2011-04-12", "2011-04-18T23"))
    v = v.isel(valid_time=slice(None, None, 6), latitude=slice(None, None, 4), longitude=slice(None, None, 4))
    lat = v.latitude.values                    # 90 .. 0
    V = v.values.astype(float)
    nt, nlat, nlon = V.shape
    glob_lat = np.concatenate([lat, -lat[-2::-1]])
    sht = spharm.Spharmt(nlon, glob_lat.size, gridtype="regular", rsphere=1.0)
    ntr = 42
    _, indxn = spharm.getspecindx(ntr)
    keep = (indxn >= 4) & (indxn <= 24)
    scale = np.where(indxn > 0, 1.0 / np.sqrt(indxn * (indxn + 1.0)), 0.0)

    band = (lat >= 25) & (lat <= 75)
    rows = []
    for t in range(nt):
        g = np.concatenate([V[t], V[t][-2::-1]], axis=0)          # even reflection
        spec = sht.grdtospec(g, ntrunc=ntr) * keep
        fb = sht.spectogrd(spec)
        gx, gy = sht.getgrad(spec * scale)
        Em = np.sqrt(fb**2 + gx**2 + gy**2)[:nlat]
        theta = np.degrees(np.arctan2(np.abs(gy), np.abs(gx)))[:nlat]   # 0 = zonal wavevector
        Ez = zonal_env(V[t])
        a = np.abs(V[t])
        pk = (a == maximum_filter(a, size=(9, 13), mode=("nearest", "wrap"))) & (a >= 20) & band[:, None]
        # orientation is ill-defined exactly at an extremum (gradient part ~ 0): sample it on a ring
        th_s = gaussian_filter(theta, sigma=(3, 4), mode=("nearest", "wrap"))
        for i, j in zip(*np.nonzero(pk), strict=True):
            rows.append((a[i, j], Ez[i, j] / a[i, j], Em[i, j] / a[i, j], th_s[i, j]))
    R = np.array(rows)
    print(f"\nPART 2  April 12-18 2011, 6-hourly, {len(R)} extrema with |v| >= 20 m/s, 25-75N")
    print(f"{'wavevector angle':18s} {'n':>5s} {'zonal E/|v| med':>16s} {'p25':>6s} {'mono E/|v| med':>16s} {'p25':>6s}")
    for lo, hi in ((0, 20), (20, 35), (35, 50), (50, 90)):
        m = (R[:, 3] >= lo) & (R[:, 3] < hi)
        if m.sum() < 5:
            continue
        print(f"{lo:3d}-{hi:<3d} deg        {m.sum():5d} {np.median(R[m, 1]):16.2f} {np.percentile(R[m, 1], 25):6.2f} "
              f"{np.median(R[m, 2]):16.2f} {np.percentile(R[m, 2], 25):6.2f}")
    print(f"all                {len(R):5d} {np.median(R[:, 1]):16.2f} {np.percentile(R[:, 1], 25):6.2f} "
          f"{np.median(R[:, 2]):16.2f} {np.percentile(R[:, 2], 25):6.2f}")
    print(f"fraction of extrema with E/|v| < 0.5:  zonal {np.mean(R[:, 1] < 0.5):.1%}   mono {np.mean(R[:, 2] < 0.5):.1%}")
