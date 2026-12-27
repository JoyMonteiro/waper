"""The scenario catalogue S01-S35 and the random zoo (tracking_reset_plan.md §5.2).

Each scenario is a function whose keyword defaults are its parameters. ``VARIANTS`` given to the
decorator are named overrides: the points of a sweep, or the twins of an invariance test.
``benchmarks/scenarios.yaml`` is the frozen copy; ``tests/synthetic/test_scenarios.py`` fails if
the two differ, so a scenario cannot change under an existing baseline without showing.

Kinds: **P** is judged against a bar, **C** is a recorded curve, **X** only documents behaviour.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .backgrounds import phase_randomised, planetary_waves, red_noise, vortex
from .dispersive import DispersivePacket
from .packets import KinematicPacket, deg_per_hour, half_max_gaussian, wrap180
from .scene import DEFAULT_DETECTION_LEVEL, Grid, Scene, compose

_REPO = Path(__file__).parents[2]


@dataclass(frozen=True)
class Scenario:
    """One catalogue entry."""

    name: str
    kind: str
    stresses: str
    build: Callable[..., Scene]
    params: dict[str, Any]
    variants: dict[str, dict[str, Any]]
    twins: dict[str, str] = field(default_factory=dict)


CATALOGUE: dict[str, Scenario] = {}


def _scenario(name: str, kind: str, stresses: str, variants=None, twins=None):
    def register(func):
        params = {k: p.default for k, p in inspect.signature(func).parameters.items()}
        CATALOGUE[name] = Scenario(
            name, kind, stresses, func, params, variants or {"default": {}}, twins or {}
        )
        return func

    return register


def build(name: str, variant: str | None = None, **overrides) -> Scene:
    """Build a scene from the catalogue.

    Args:
        name: Scenario id, ``"S01"`` to ``"S35"``.
        variant: Named variant; the first one if omitted.
        overrides: Parameters to change, for instance ``dt_hours``.
    """
    spec = CATALOGUE[name]
    variant = next(iter(spec.variants)) if variant is None else variant
    scene = spec.build(**{**spec.params, **spec.variants[variant], **overrides})
    scene.name = f"{name}/{variant}"
    return scene


def catalogue_as_dict() -> dict[str, Any]:
    """The catalogue as plain data, in the layout of ``benchmarks/scenarios.yaml``."""
    return {
        s.name: {
            "function": s.build.__name__, "kind": s.kind, "stresses": s.stresses,
            "params": s.params, "variants": s.variants, "twins": s.twins,
        }
        for s in CATALOGUE.values()
    }


# --- helpers -----------------------------------------------------------------------------------


def _coherent_phase(first: KinematicPacket, lon0: float) -> float:
    """``phase0`` that makes a second packet with the same k and c_p share the first's carrier."""
    return first.phase0 + float(first.wavenumber) * (lon0 - first.lon0)  # type: ignore[arg-type]


def _has_valley(a: KinematicPacket, b: KinematicPacket, hour: float) -> bool:
    """Whether the summed envelopes of two packets have a minimum between their centres."""
    h = np.array([hour])
    ta, tb = a.track(h), b.track(h)
    gap = float(wrap180(tb.lon - ta.lon)[0])
    x = np.linspace(0.0, gap, 201)
    total = ta.amplitude[0] * half_max_gaussian(x / ta.half_width[0]) + tb.amplitude[
        0
    ] * half_max_gaussian((x - gap) / tb.half_width[0])
    return bool(total[1:-1].min() < min(total[0], total[-1]) - 1e-9)


def _absorb(strong: KinematicPacket, weak: KinematicPacket, start: float, end: float):
    """Let ``weak`` end in ``strong`` once their envelopes no longer have a valley between them.

    From then on the weak packet travels with the strong one and fades over 24 h. Returns the
    weak packet with its truth ended, and the merge hour; ``None`` if they never merge.
    """
    hours = np.arange(start, end, 1.0)
    meet = next((h for h in hours if not _has_valley(strong, weak, h)), None)
    if meet is None:
        return None
    amp, c_g = weak.amplitude, weak.c_g

    def fading(t):
        base = amp(t) if callable(amp) else np.full(np.shape(t), amp, dtype=float)
        return base * np.clip(1.0 - (t - meet) / 24.0, 0.0, 1.0)

    def speed(t):
        return np.where(np.asarray(t) < meet, c_g, strong.c_g)

    return replace(weak, amplitude=fading, c_g=speed, truth_end=meet,
                   truth_amplitude=weak.amplitude), float(meet)


def _life(amplitude: float, start: float, end: float, ramp: float = 24.0):
    """Amplitude that rises from zero at ``start`` and is back at zero at ``end``."""
    def amp(t):
        s = np.clip(np.minimum(np.asarray(t) - start, end - np.asarray(t)) / ramp, 0.0, 1.0)
        return amplitude * np.sin(0.5 * np.pi * s) ** 2

    return amp


def _smooth_noise(seed: int, hours: float, memory: float, columns: int) -> np.ndarray:
    """Hourly AR(1) standard-normal series, one per column."""
    rng = np.random.default_rng(seed)
    rho = np.exp(-1.0 / memory)
    out = np.empty((int(hours) + 2, columns))
    out[0] = rng.normal(size=columns)
    for i in range(1, len(out)):
        out[i] = rho * out[i - 1] + np.sqrt(1 - rho**2) * rng.normal(size=columns)
    return out


# --- A. propagation ----------------------------------------------------------------------------


def _single(*, days, res, dt_hours, hemisphere="north", at_hours=None, meta=None,
            background=None, detection_level=DEFAULT_DETECTION_LEVEL, **packet) -> Scene:
    args = {"packet_id": 1, "lon0": 40.0, "lat0": 50.0, "wavenumber": 7.0, "amplitude": 35.0}
    grid = Grid(days, res, dt_hours, hemisphere, at_hours)
    return compose("", [KinematicPacket(**{**args, **packet})], grid, meta=meta,
                   background=background, detection_level=detection_level)


@_scenario("S01", "P", "Downstream development: identity through full turnover of crests")
def downstream_development(c_g=25.0, c_p=8.0, amplitude=35.0, lon0=40.0, hemisphere="north",
                           days=8.0, res=2.5, dt_hours=6.0):
    """One packet with c_g > c_p."""
    return _single(c_g=c_g, c_p=c_p, amplitude=amplitude, lon0=lon0, hemisphere=hemisphere,
                   days=days, res=res, dt_hours=dt_hours)


@_scenario("S02", "P", "Non-dispersive control: phase and group speed agree")
def non_dispersive(c=12.0, days=8.0, res=2.5, dt_hours=6.0):
    """One packet with c_g = c_p."""
    return _single(c_g=c, c_p=c, days=days, res=res, dt_hours=dt_hours)


@_scenario("S03", "P", "Quasi-stationary wave with propagating energy")
def stationary_phase(c_g=20.0, days=8.0, res=2.5, dt_hours=6.0):
    """One packet with c_p = 0."""
    return _single(c_g=c_g, c_p=0.0, days=days, res=res, dt_hours=dt_hours)


@_scenario("S04", "P", "Long waves: crests move west while the packet moves east")
def retrograde_phase(c_g=20.0, c_p=-6.0, wavenumber=4.0, half_width=40.0,
                     days=8.0, res=2.5, dt_hours=6.0):
    """One packet with c_p < 0."""
    return _single(c_g=c_g, c_p=c_p, wavenumber=wavenumber, half_width=half_width,
                   days=days, res=res, dt_hours=dt_hours)


@_scenario("S05", "P", "Stationary envelope: must not be dropped by an eastward-motion prior")
def stationary_envelope(c_p=12.0, days=8.0, res=2.5, dt_hours=6.0):
    """One packet with c_g = 0."""
    return _single(c_g=0.0, c_p=c_p, lon0=180.0, days=days, res=res, dt_hours=dt_hours)


@_scenario("S06", "P", "Emergent rather than prescribed group speed")
def dispersive_packet(amplitude=35.0, wavenumber=7.0, bandwidth=2.0, mean_flow=15.0,
                      meridional_wavenumber=2.0, days=8.0, res=2.5, dt_hours=6.0):
    """One Tier D packet."""
    packet = DispersivePacket(1, 40.0, 50.0, amplitude, wavenumber, bandwidth, mean_flow,
                              meridional_wavenumber)
    return compose("", [packet], Grid(days, res, dt_hours),
                   meta={"c_g": packet.group_speed(), "c_p": packet.phase_speed()})


# --- B. amplitude and thresholds ---------------------------------------------------------------


@_scenario("S07", "C", "Per-crest flicker across node_pruning_threshold while the packet is strong",
           {"depth_0": {"depth": 0.0},
            **{f"depth_{d:.1f}_seed_{s}": {"depth": d, "seed": s}
               for d, seeds in ((0.4, (0, 1, 2)), (0.6, (13, 25, 31)), (0.8, (25, 31, 63)))
               for s in seeds}})
def crest_flicker(depth=0.6, seed=0, amplitude=42.0, half_width=45.0, memory_hours=9.0,
                  c_g=22.0, c_p=8.0, days=8.0, res=2.5, dt_hours=6.0):
    """Each crest is scaled by 1 − depth · dip, the dip being its own.

    A crest's dip is 0 while its AR(1) series u (uniform in 0-1) is below 0.6 and rises to 1 at
    u = 0.85, so it is down about a third of the time, for one to three steps, whatever its
    neighbours do. ``meta["max_share_below_20"]`` is the largest share, over timesteps, of the
    crests at 20 m/s or more without flicker that are below 20 m/s with it.

    The seeds in the catalogue are the first ones, from 0, for which that share is above zero and
    never more than one half: the case the bar of plan §6 is stated for. They were chosen from
    the truth alone. Depth 0 is the control: a break there is not caused by flicker.
    """
    from scipy.special import ndtr

    offset, columns = 60, 121
    u = ndtr(_smooth_noise(seed, days * 24, memory_hours, columns))

    def factor(number, hour):
        i = min(int(hour), len(u) - 2)
        w = hour - i
        row = (1 - w) * u[i] + w * u[i + 1]
        own = row[np.clip(np.asarray(number) + offset, 0, columns - 1)]
        return 1.0 - depth * np.clip((own - 0.6) / 0.25, 0.0, 1.0)

    kw = {"c_g": c_g, "c_p": c_p, "amplitude": amplitude, "half_width": half_width}
    scene = _single(days=days, res=res, dt_hours=dt_hours, crest_factor=factor, **kw)
    steady = _single(days=days, res=res, dt_hours=dt_hours, **kw).truth.lineages
    both = scene.truth.lineages.merge(steady, on=["lineage_id", "time"], suffixes=("", "_steady"))
    both = both[both.signed_amplitude_steady.abs() >= 20]
    below = both.signed_amplitude.abs() < 20
    scene.meta["max_share_below_20"] = float(below.groupby(both.time).mean().max())
    return scene


@_scenario("S08", "X", "Whole packet drops below the detection level for a while, then returns",
           {f"fade_{h}h": {"fade_hours": float(h)} for h in (6, 12, 18, 24, 36, 48, 72)})
def fade_and_return(fade_hours=12.0, fade_start=72.0, amplitude=35.0, floor=5.0, c_g=20.0, c_p=8.0,
                    days=10.0, res=2.5, dt_hours=6.0):
    """Amplitude is below 20 m/s for ``fade_hours``, changing at 2.5 m/s per hour either side."""
    def amp(t):
        t = np.asarray(t, dtype=float)
        inside = np.minimum(t - fade_start, fade_start + fade_hours - t)
        return np.clip(20.0 - 2.5 * inside, floor, amplitude)

    return _single(c_g=c_g, c_p=c_p, amplitude=amp, days=days, res=res, dt_hours=dt_hours)


@_scenario("S09", "P", "Genesis from zero, growth and decay to zero")
def genesis_and_lysis(amplitude=38.0, grow_hours=72.0, decay_hours=72.0, start=24.0, end=264.0,
                      c_g=20.0, c_p=8.0, days=12.0, res=2.5, dt_hours=6.0):
    """Amplitude rises linearly from zero, holds, and falls back to zero."""
    def amp(t):
        t = np.asarray(t, dtype=float)
        return amplitude * np.clip(np.minimum((t - start) / grow_hours, (end - t) / decay_hours), 0, 1)

    return _single(c_g=c_g, c_p=c_p, amplitude=amp, days=days, res=res, dt_hours=dt_hours,
                   truth_start=start, truth_end=end)


@_scenario("S10", "P", "Troughs deeper than ridges: centre bias of amplitude weighting")
def asymmetric_crests(trough_ratio=1.75, amplitude=35.0, c_g=22.0, c_p=8.0,
                      days=8.0, res=2.5, dt_hours=6.0):
    """Troughs 1.75 times as deep as ridges, at the same mean amplitude."""
    return _single(c_g=c_g, c_p=c_p, amplitude=amplitude, trough_ratio=trough_ratio,
                   days=days, res=res, dt_hours=dt_hours)


@_scenario("S11", "P", "Pulsing that mimics energy handoff between neighbouring crests")
def pulsing(depth=0.25, amplitude=35.0, c_g=25.0, c_p=8.0, days=8.0, res=2.5, dt_hours=6.0):
    """Amplitude oscillates once per crest that the packet centre passes."""
    per_hour = deg_per_hour(c_g - c_p, 50.0) / (180.0 / 7.0)
    return _single(c_g=c_g, c_p=c_p, days=days, res=res, dt_hours=dt_hours,
                   amplitude=lambda t: amplitude * (1 + depth * np.cos(2 * np.pi * per_hour * t)))


@_scenario("S12", "C", "Weak subtropical packets: threshold scaling",
           {"ramp_8_15": {"first": 8.0, "last": 15.0},
            **{f"peak_{a}": {"first": float(a), "last": float(a)} for a in (8, 10, 12, 15, 20, 25)}})
def subtropical_amplitude(first=8.0, last=15.0, lat0=30.0, detection_level=6.0, c_g=15.0, c_p=6.0,
                          days=10.0, res=2.5, dt_hours=6.0):
    """A packet at 30°N whose amplitude goes linearly from ``first`` to ``last``."""
    return _single(c_g=c_g, c_p=c_p, lat0=lat0, lat_half=8.0, wavenumber=6.0,
                   amplitude=lambda t: first + (last - first) * np.asarray(t) / (24 * days),
                   detection_level=detection_level, days=days, res=res, dt_hours=dt_hours)


# --- C. multiple packets -----------------------------------------------------------------------


@_scenario("S13", "C", "Welding: two packets on one waveguide with a valley between them",
           {f"sep_{s:g}_valley_{int(100 * d)}": {"separation": s, "valley_depth": d}
            for s in (1.0, 1.5, 2.0, 3.0) for d in (0.25, 0.5, 0.75, 0.9)})
def two_packets_one_waveguide(separation=1.5, valley_depth=0.5, half_width=15.0, amplitude=35.0,
                              c_g=20.0, c_p=8.0, days=8.0, res=2.5, dt_hours=6.0):
    """Two equal packets with one carrier, travelling together.

    ``separation`` is the distance between centres in packet widths (twice ``half_width``).
    Between the centres the envelope is A (1 − valley_depth · sin²(π x)), x being the fraction of
    the way across, so separation and valley depth are set independently. Outside it is Gaussian.
    """
    gap = 2 * half_width * separation

    def side(sign):
        def shape(dlon, _hour):
            inward = sign * dlon
            valley = 1.0 - valley_depth * np.sin(np.pi * np.clip(inward, 0, gap / 2) / gap) ** 2
            # each point between the centres belongs to exactly one side: the cut sits a hair
            # east of the midpoint, where no grid point can be
            mine = inward < gap / 2 + sign * 1e-6
            return np.where(inward <= 0, half_max_gaussian(dlon / half_width),
                            np.where(mine, valley, 0.0))
        return shape

    west = KinematicPacket(1, 40.0, 50.0, c_g, c_p, 7.0, amplitude, half_width, zonal_shape=side(1))
    east = replace(west, packet_id=2, lon0=40.0 + gap, zonal_shape=side(-1),
                   phase0=_coherent_phase(west, 40.0 + gap))
    scene = compose("", [west, east], Grid(days, res, dt_hours))
    line = np.linspace(40.0, 40.0 + gap, 401)
    env = sum(p.envelope(np.zeros(1), np.array([50.0]), line)[0, 0] for p in (west, east))
    scene.meta["valley_depth"] = float(1 - np.min(env) / amplitude)
    return scene


@_scenario("S14", "P", "A fast weak packet catches a slow strong one: merge, stronger survives")
def overtaking_merge(gap=100.0, strong=38.0, weak=26.0, slow=15.0, fast=32.0, c_p=8.0,
                     half_width=22.0, hemisphere="north", days=9.0, res=2.5, dt_hours=6.0):
    """The merge is the first hour at which the summed envelopes have no valley between centres."""
    b = KinematicPacket(1, 40.0 + gap, 50.0, slow, c_p, 7.0, strong, half_width)
    a = replace(b, packet_id=2, lon0=40.0, c_g=fast, amplitude=weak,
                phase0=_coherent_phase(b, 40.0))
    merged = _absorb(b, a, 0.0, days * 24)
    if merged is None:
        raise ValueError("the packets never merge")
    a, hour = merged
    return compose("", [b, a], Grid(days, res, dt_hours, hemisphere),
                   events=[(hour, "merge", 2, 1)])


@_scenario("S15", "P", "One envelope bifurcates: split, parent follows the stronger child")
def bifurcation(leave_hour=60.0, parent=38.0, child=28.0, slow=14.0, fast=32.0, c_p=8.0,
                half_width=22.0, days=9.0, res=2.5, dt_hours=6.0):
    """A weaker child grows inside the parent and leaves it at a higher group speed.

    The split is the first hour at which the summed envelopes have a valley between centres.
    """
    p = KinematicPacket(1, 40.0, 50.0, slow, c_p, 7.0, parent, half_width)
    c = replace(
        p, packet_id=2,
        c_g=lambda t: np.where(np.asarray(t) < leave_hour, slow, fast),
        amplitude=lambda t: child * np.clip((np.asarray(t) - leave_hour + 24.0) / 48.0, 0, 1),
    )
    hour = next(h for h in np.arange(leave_hour + 24, days * 24) if _has_valley(p, c, h))
    c = replace(c, truth_start=float(hour))
    return compose("", [p, c], Grid(days, res, dt_hours), events=[(float(hour), "split", 2, 1)])


@_scenario("S16", "P", "Two waveguides: independent packets pass at the same longitudes")
def two_waveguides(lat_south=30.0, lat_north=60.0, days=8.0, res=2.5, dt_hours=6.0):
    """Packets at 30°N and 60°N; the northern one overtakes the southern one."""
    south = KinematicPacket(1, 100.0, lat_south, 18.0, 8.0, 7.0, 35.0, 25.0, 8.0)
    north = KinematicPacket(2, 40.0, lat_north, 24.0, 6.0, 5.0, 35.0, 30.0, 8.0, phase0=60.0)
    return compose("", [south, north], Grid(days, res, dt_hours))


@_scenario("S17", "X", "One packet across two waveguides: connected, not coincident",
           {"extended": {"two_jets": False}, "two_jets": {"two_jets": True}})
def spanning_packet(two_jets=False, phase_tilt=0.5, c_g=20.0, c_p=8.0, days=8.0, res=2.5,
                    dt_hours=6.0):
    """Tilted crests from 25°N to 65°N, or phase-locked crests on jets at 30°N and 60°N."""
    kw: dict[str, Any] = {"lat_half": 20.0}
    if two_jets:
        kw = {"lat_half": 23.0, "meridional_shape": lambda dlat: np.maximum(
            half_max_gaussian((dlat - 15) / 8), half_max_gaussian((dlat + 15) / 8))}
    return _single(lat0=45.0, wavenumber=6.0, c_g=c_g, c_p=c_p, phase_tilt=phase_tilt,
                   days=days, res=res, dt_hours=dt_hours, **kw)


@_scenario("S18", "P", "Waveguide transfer: the centre migrates from 60°N to 30°N")
def waveguide_transfer(lat_first=60.0, lat_last=30.0, leave=36.0, arrive=156.0, c_g=22.0, c_p=8.0,
                       days=8.0, res=2.5, dt_hours=6.0):
    """Identity through a change of jet."""
    return _single(
        lat0=lambda t: np.interp(t, [leave, arrive], [lat_first, lat_last]), c_g=c_g, c_p=c_p,
        wavenumber=6.0, days=days, res=res, dt_hours=dt_hours)


@_scenario("S19", "P", "Crowding: six packets with random births and deaths",
           {f"seed_{s}": {"seed": s} for s in (1001, 1002, 1003)})
def dense_scene(seed=1001, count=6, days=15.0, res=2.5, dt_hours=6.0):
    """The zoo with a fixed number of packets, no background, no merges and no fades."""
    packets, events = random_packets(seed, count=count, days=days, merges=0.0, fades=0.0,
                                     peak=(26.0, 45.0))
    return compose("", packets, Grid(days, res, dt_hours), events=events)


# --- D. shape change ---------------------------------------------------------------------------


@_scenario("S20", "P", "Smearing: the packet spreads, chirps and sinks through the floor")
def smearing(amplitude=40.0, focus_day=0.0, decay_hours=480.0, days=10.0, res=2.5, dt_hours=6.0):
    """A Tier D packet spreading from its focus, with a slow extra loss of amplitude."""
    packet = DispersivePacket(1, 40.0 + 24.0 * focus_day, 50.0, amplitude, 7.0, 2.5, 12.0, 1.0,
                              focus_day * 24.0, decay_hours=decay_hours)
    return compose("", [packet], Grid(days, res, dt_hours))


@_scenario("S21", "P", "Focusing: S20 backwards in time, still travelling east")
def focusing(amplitude=40.0, decay_hours=480.0, days=10.0, res=2.5, dt_hours=6.0):
    """The same packet arriving at its focus at the end of the scene."""
    return smearing(amplitude, days, decay_hours, days, res, dt_hours)


@_scenario("S22", "P", "Waveguide narrows and widens at constant energy")
def meridional_squeeze(wide=12.0, narrow=6.0, amplitude=28.0, c_g=20.0, c_p=8.0,
                       days=8.0, res=2.5, dt_hours=6.0):
    """Meridional width W goes wide → narrow → wide; amplitude ∝ W^(−1/2)."""
    def width(t):
        return narrow + (wide - narrow) * np.cos(np.pi * np.asarray(t) / (24 * days)) ** 2

    return _single(c_g=c_g, c_p=c_p, lat_half=width,
                   amplitude=lambda t: amplitude * np.sqrt(wide / width(t)),
                   days=days, res=res, dt_hours=dt_hours)


@_scenario("S23", "C", "Meandering waveguide; with S01 the trigger for the streamline transform",
           {f"meander_{a}": {"meander_deg": float(a)} for a in (0, 5, 10, 15)})
def meandering_waveguide(meander_deg=15.0, meander_wavenumber=2, c_g=25.0, c_p=8.0,
                         days=8.0, res=2.5, dt_hours=6.0):
    """S01 on a jet whose latitude is 50 + meander · sin(2 λ)."""
    return _single(c_g=c_g, c_p=c_p, days=days, res=res, dt_hours=dt_hours,
                   meander=lambda lon: meander_deg * np.sin(np.deg2rad(meander_wavenumber * lon)))


@_scenario("S24", "P", "Strong tilt of axis and crests, and tilt that changes sign",
           {"sw_ne": {"slope_first": 0.5, "slope_last": 0.5},
            "nw_se": {"slope_first": -0.5, "slope_last": -0.5},
            "changing": {"slope_first": -0.5, "slope_last": 0.5}})
def tilted_packet(slope_first=0.5, slope_last=0.5, crest_tilt=1.0, c_g=22.0, c_p=8.0,
                  days=8.0, res=2.5, dt_hours=6.0):
    """The axis climbs ``slope`` degrees of latitude per degree of longitude; crests lean too."""
    def slope(t):
        return slope_first + (slope_last - slope_first) * np.asarray(t) / (24 * days)

    return _single(c_g=c_g, c_p=c_p, axis_slope=slope, days=days, res=res, dt_hours=dt_hours,
                   phase_tilt=lambda t: 2 * crest_tilt * slope(t))


@_scenario("S25", "P", "Wavenumber drifts from 5 to 8 along the path")
def wavenumber_drift(first=5.0, last=8.0, c_g=22.0, c_p=8.0, days=8.0, res=2.5, dt_hours=6.0):
    """Band edges of the amplitude filter."""
    return _single(c_g=c_g, c_p=c_p, half_width=30.0,
                   wavenumber=lambda t: first + (last - first) * np.asarray(t) / (24 * days),
                   days=days, res=res, dt_hours=dt_hours)


@_scenario("S26", "X", "Extremes of length: a circumglobal train and a single couplet",
           {"circumglobal": {"circumglobal": True}, "couplet": {"circumglobal": False}})
def extreme_length(circumglobal=True, c_g=20.0, c_p=8.0, days=8.0, res=2.5, dt_hours=6.0):
    """Wavenumber 5 all the way round (its centre is then meaningless), or one trough and ridge."""
    kw: dict[str, Any] = (
        {"half_width": 180.0, "zonal_shape": lambda dlon, _h: np.ones_like(dlon)}
        if circumglobal else {"half_width": 18.0, "phase0": 90.0, "c_p": c_g}
    )
    return _single(**{"c_g": c_g, "c_p": c_p, "wavenumber": 5.0, "days": days, "res": res,
                      "dt_hours": dt_hours, **kw})


# --- E. things that are not packets ------------------------------------------------------------


@_scenario("S27", "P", "Red noise only: false alarms",
           {"rms_5": {"rms": 5.0}, "rms_8": {"rms": 8.0}, "rms_12": {"rms": 12.0}})
def noise_only(rms=5.0, seed=27, days=60.0, res=2.5, dt_hours=6.0):
    """Sixty days of noise. The bar is set on rms 5 m/s; the louder ones are recorded."""
    grid = Grid(days, res, dt_hours)
    return compose("", [], grid, background=red_noise(
        grid.hours, grid.abs_lat, grid.lon, rms=rms, seed=seed))


@_scenario("S28", "X", "Isolated stationary vortex without a wave train")
def cutoff_low(amplitude=30.0, radius_km=600.0, days=5.0, res=2.5, dt_hours=6.0):
    """A cut-off low."""
    grid = Grid(days, res, dt_hours)
    return compose("", [], grid, background=vortex(
        grid.hours, grid.abs_lat, grid.lon, amplitude=amplitude, radius_km=radius_km))


@_scenario("S29", "P", "Stationary planetary waves plus one transient packet")
def planetary_plus_packet(days=8.0, res=2.5, dt_hours=6.0):
    """Wavenumbers 1-3 with amplitudes 8, 6 and 5 m/s under a 32 m/s packet."""
    grid = Grid(days, res, dt_hours)
    return _single(c_g=22.0, c_p=8.0, amplitude=32.0, days=days, res=res, dt_hours=dt_hours,
                   background=planetary_waves(grid.hours, grid.abs_lat, grid.lon))


@_scenario("S30", "C", "Known packets injected into a surrogate of real data",
           {f"snr_{s:g}": {"snr": s} for s in (1.5, 2.0, 3.0, 4.0, 6.0)})
def injected_packets(snr=3.0, amplitude=35.0, seed=30, source="datasets/forecast_bust.nc",
                     days=6.75, res=2.5, dt_hours=6.0):
    """Two packets in a phase-randomised April 2011 field whose rms (20-80°N) is amplitude/snr."""
    from waper.io.fields import load_v

    grid = Grid(days, res, dt_hours)
    real = load_v(_REPO / source, coarsen=None).load()
    real = real.pad(longitude=(1, 1), mode="wrap")
    lon = real.longitude.values.copy()
    lon[0] -= 360.0
    lon[-1] += 360.0
    hours = (real.time.values - real.time.values[0]) / np.timedelta64(1, "h")
    real = real.assign_coords(longitude=lon, time=hours).interp(
        time=grid.hours, latitude=grid.abs_lat, longitude=grid.lon)
    noise = phase_randomised(real.values, seed)
    band = (grid.abs_lat > 20) & (grid.abs_lat < 80)
    noise *= amplitude / snr / noise[:, band].std()
    a = KinematicPacket(1, 30.0, 50.0, 22.0, 8.0, 7.0, amplitude)
    b = KinematicPacket(2, 200.0, 45.0, 26.0, 6.0, 6.0, amplitude, phase0=90.0)
    return compose("", [a, b], grid, background=noise)


# --- F. geometry and sampling ------------------------------------------------------------------


@_scenario("S31", "P", "Crossing 0°/360° and the dateline changes nothing",
           {"interior": {"lon0": 20.0}, "prime_meridian": {"lon0": 290.0}, "dateline": {"lon0": 110.0}},
           {"prime_meridian": "S31/interior", "dateline": "S31/interior"})
def wraparound(lon0=20.0, days=5.0, res=2.5, dt_hours=6.0):
    """S01 for five days (150° of travel) from three starting longitudes."""
    return downstream_development(lon0=lon0, days=days, res=res, dt_hours=dt_hours)


@_scenario("S32", "P", "High latitude: converging meridians")
def high_latitude(lat0=72.0, lat_half=6.0, wavenumber=4.0, half_width=40.0, c_g=15.0, c_p=5.0,
                  days=8.0, res=2.5, dt_hours=6.0):
    """A packet centred at 72°N."""
    return _single(lat0=lat0, lat_half=lat_half, wavenumber=wavenumber, half_width=half_width,
                   c_g=c_g, c_p=c_p, days=days, res=res, dt_hours=dt_hours)


@_scenario("S33", "P", "Southern-hemisphere mirror of S01 and S14",
           {"S01": {"mirror_of": "S01"}, "S14": {"mirror_of": "S14"}},
           {"S01": "S01/default", "S14": "S14/default"})
def southern_mirror(mirror_of="S01", res=2.5, dt_hours=6.0):
    """The same scene reflected in the equator."""
    return build(mirror_of, hemisphere="south", res=res, dt_hours=dt_hours)


@_scenario("S34", "P", "One continuous scene sampled at different resolutions",
           {f"{r:g}deg_{h}h": {"res": r, "dt_hours": float(h)}
            for r in (2.5, 1.0, 0.25) for h in (6, 3, 1)},
           {f"{r:g}deg_{h}h": "S34/2.5deg_6h"
            for r in (2.5, 1.0, 0.25) for h in (6, 3, 1) if (r, h) != (2.5, 6)})
def resolution(days=5.0, res=2.5, dt_hours=6.0):
    """S01 for five days."""
    return downstream_development(days=days, res=res, dt_hours=dt_hours)


@_scenario("S35", "P", "A missing and a duplicated timestep",
           {"regular": {"fault": "none"}, "missing": {"fault": "missing"},
            "duplicated": {"fault": "duplicated"}},
           {"missing": "S35/regular", "duplicated": "S35/regular"})
def irregular_time(fault="none", index=10, days=6.0, res=2.5, dt_hours=6.0):
    """S01 for six days with one step dropped or repeated."""
    hours = list(Grid(days, res, dt_hours).hours)
    if fault == "missing":
        del hours[index]
    elif fault == "duplicated":
        hours.insert(index, hours[index])
    return _single(c_g=25.0, c_p=8.0, days=days, res=res, dt_hours=dt_hours,
                   at_hours=tuple(float(h) for h in hours))


# --- G. the zoo --------------------------------------------------------------------------------

#: Share of the variance of the zoo's noise in zonal wavenumbers 1-15, and their memory. With it the
#: zoo, packets included, has the zonal spectrum of ERA5 v at 300 hPa, 20-80N, April-December 2024.
#: Measured by ``scripts/calibrate_zoo_noise.py`` on 2026-12-24, before any tracker was run on it.
ZOO_NOISE_SPECTRUM = (0.045, 0.093, 0.142, 0.099, 0.111, 0.093, 0.061, 0.046, 0.041, 0.053,
                      0.058, 0.050, 0.042, 0.036, 0.031)
ZOO_NOISE_MEMORY_HOURS = (226.0, 137.0, 112.0, 67.0, 55.0, 54.0, 44.0, 39.0, 34.0, 28.0,
                          24.0, 21.0, 19.0, 18.0, 17.0)

#: Standard deviation (degrees) of the tilt of the zoo's packets, poleward and equatorward alike.
#: With it the waves of the zoo lean as much as those of ERA5 v at 300 hPa, 25-70N, April-December
#: 2024. Measured by ``scripts/calibrate_zoo_tilt.py`` on 2026-12-24, before any tracker was run.
ZOO_TILT_SD = 27.0
ZOO_TILT_MAX = 60.0


@dataclass(frozen=True)
class ZooPacket(KinematicPacket):
    """A random packet that remembers the numbers it was drawn with."""

    stated: dict[str, Any] = field(default_factory=dict)


def _draw_packet(rng, ident: int, total: float, peak) -> ZooPacket:
    days = rng.uniform(2.0, 10.0)
    start = rng.uniform(0.0, max(total - 24.0 * days, 0.0) + 24.0)
    end = start + 24.0 * days
    lat, c_g, amp = rng.uniform(32.0, 65.0), rng.uniform(15.0, 35.0), rng.uniform(*peak)
    lon0 = rng.uniform(0.0, 360.0) - float(deg_per_hour(c_g, lat)) * start
    return ZooPacket(
        ident, lon0, lat, c_g, rng.uniform(0.0, 15.0), float(rng.integers(4, 10)),
        _life(amp, start, end), rng.uniform(20.0, 50.0), rng.uniform(7.0, 11.0),
        phase0=rng.uniform(0.0, 360.0), truth_start=start, truth_end=end,
        stated={"c_g": c_g, "days": days, "peak": amp, "start": start, "end": end},
    )


def _apart(a: ZooPacket, b: ZooPacket, margin: float = 0.0) -> bool:
    """Far enough apart, at every common hour, that nobody would call them one packet.

    Either 25° of latitude (and ``margin``), or 1.5 times the sum of the half-widths in longitude, which leaves a
    valley of about 58% between two equal Gaussians.
    """
    hours = np.arange(max(a.truth_start, b.truth_start), min(a.truth_end, b.truth_end), 3.0)
    if hours.size == 0:
        return True
    ta, tb = a.track(hours), b.track(hours)
    gap = np.abs(wrap180(ta.lon - tb.lon))
    return bool(np.all(
        (np.abs(ta.lat - tb.lat) >= 25.0 + margin) | (gap >= 1.5 * (ta.half_width + tb.half_width))))


def _merging_partner(rng, host: ZooPacket, ident: int):
    """A weaker packet on the host's waveguide that catches it from behind."""
    start, end = host.stated["start"], host.stated["end"]
    c_g = min(host.stated["c_g"] + rng.uniform(10.0, 18.0), 48.0)
    half, lat = rng.uniform(20.0, 30.0), float(host.lat0)  # type: ignore[arg-type]
    peak = rng.uniform(0.6, 0.8) * host.stated["peak"]
    meet = rng.uniform(start + 48.0, end - 48.0)
    behind = float(deg_per_hour(c_g - host.stated["c_g"], lat)) * meet + half + float(
        host.half_width)  # type: ignore[arg-type]
    lon0 = host.lon0 - behind
    weak = ZooPacket(
        ident, lon0, lat, c_g, host.c_p, host.wavenumber, _life(peak, start, end), half,
        host.lat_half, phase0=_coherent_phase(host, lon0), truth_start=start, truth_end=end,
        stated={"c_g": c_g, "days": host.stated["days"], "peak": peak, "start": start,
                "end": end, "merges": True},
    )
    if abs(float(wrap180(weak.track(np.array([start])).lon - host.track(np.array([start])).lon)[0])
           ) < 1.5 * (half + float(host.half_width)):  # type: ignore[arg-type]
        return None  # too close from the start to count as two packets
    return _absorb(host, weak, start + 36.0, end - 36.0)


def random_packets(seed: int, *, count: int | None = None, days: float = 15.0,
                   merges: float = 0.3, fades: float = 0.3, peak=(15.0, 50.0)):
    """Draw the packets of one zoo scene.

    Args:
        seed: Random seed.
        count: Number of packets; drawn from 2 to 6 if omitted. Fewer are returned if there is
            no room for more.
        days: Length of the scene.
        merges: Probability that a packet is joined by a weaker one that merges into it.
        fades: Probability that a packet living five days or more dips to 30% for a while.
        peak: Range of peak amplitudes (m/s).

    Returns:
        The packets and the merge events.
    """
    rng = np.random.default_rng(seed)
    wanted = int(rng.integers(2, 7)) if count is None else count
    packets: list[ZooPacket] = []
    events: list[tuple[float, str, int, int]] = []
    for _ in range(3000):
        if len(packets) >= wanted:
            break
        new = _draw_packet(rng, len(packets) + 1, 24.0 * days, peak)
        if not all(_apart(new, old) for old in packets):
            continue
        long_lived = new.stated["days"] >= 5.0
        if long_lived and len(packets) + 2 <= wanted and rng.random() < merges:
            merged = _merging_partner(rng, new, len(packets) + 2)
            if merged is not None and all(_apart(merged[0], old) for old in packets):
                packets += [new, merged[0]]
                events.append((merged[1], "merge", merged[0].packet_id, new.packet_id))
                continue
        if long_lived and rng.random() < fades:
            middle = rng.uniform(new.stated["start"] + 48.0, new.stated["end"] - 48.0)
            width = rng.uniform(6.0, 18.0)
            steady = new.amplitude

            def dipping(t, steady=steady, middle=middle, width=width):
                dip = 0.7 * np.exp(-0.5 * ((np.asarray(t) - middle) / width) ** 2)
                return steady(t) * (1.0 - dip)

            new = replace(new, amplitude=dipping, stated={**new.stated, "fades": True})
        packets.append(new)
    return packets, events


def _reach(p: KinematicPacket) -> float:
    """Degrees of latitude from the centre to the point of the axis where the envelope halves."""
    return abs(float(p.axis_slope) * float(p.half_width))  # type: ignore[arg-type]


def _lean(p: ZooPacket, angle: float) -> ZooPacket:
    """Turn a packet about its centre, ``angle`` degrees poleward of east.

    Its length, width and wavelength are kept, measured in degrees of arc at its latitude, and its
    crests stay at right angles to its axis. That is the geometry of a stationary Rossby wave,
    whose energy travels along the wavevector: poleward for a positive angle, equatorward for a
    negative one. The centre stays on its latitude circle and moves at the same speed.
    """
    if angle == 0:
        return replace(p, stated={**p.stated, "tilt": 0.0})
    a, squeeze = np.deg2rad(angle), np.cos(np.deg2rad(float(p.lat0)))  # type: ignore[arg-type]
    return replace(
        p, wavenumber=float(p.wavenumber / np.cos(a)),
        half_width=float(p.half_width * np.cos(a)),
        lat_half=float(p.lat_half / np.cos(a)),
        axis_slope=float(np.tan(a) * squeeze),
        phase_tilt=float(-np.sin(a) * np.cos(a) / squeeze), stated={**p.stated, "tilt": angle})


def lean_packets(packets: Sequence[ZooPacket], events, seed: int, *, sd: float = ZOO_TILT_SD,
                 angles: Sequence[float] | None = None) -> list[ZooPacket]:
    """Tilt the packets of a zoo scene; everything else about them stays as drawn.

    The angles are normal with mean 0 and standard deviation ``sd``. They are cut at 60 degrees,
    and where the axis would leave 15-80 degrees latitude before the envelope has halved. Two packets
    that merge stay upright, since they share a waveguide. So does a packet that would otherwise
    come close to one at another latitude.
    """
    if angles is None:
        angles = np.random.default_rng([seed, 2]).normal(0.0, sd, len(packets)).tolist()
    merging = {i for _, _, *pair in events for i in pair}
    out = [_lean(p, 0.0) for p in packets]
    for n, (p, angle) in enumerate(zip(packets, angles, strict=True)):
        if p.packet_id in merging:
            continue
        lat = float(p.lat0)  # type: ignore[arg-type]
        length = float(p.half_width) * np.cos(np.deg2rad(lat))  # type: ignore[arg-type]
        room = np.rad2deg(np.arcsin(min(1.0, min(lat - 15.0, 80.0 - lat) / length)))
        limit = min(ZOO_TILT_MAX, float(room))
        new = _lean(p, float(np.clip(angle, -limit, limit)))
        if all(_apart(new, old, margin=_reach(new) + _reach(old))
               for m, old in enumerate(out) if m != n and new.stated["tilt"]):
            out[n] = new
    return out


def random_scene(seed: int, *, days: float = 15.0, res: float = 2.5, dt_hours: float = 6.0,
                 tilt_sd: float = ZOO_TILT_SD) -> Scene:
    """One scene of the zoo: 2-6 random packets, most of them tilted, over noise of 3-6 m/s rms.

    The noise has the zonal spectrum and memory of ERA5 (``ZOO_NOISE_SPECTRUM``), but not its
    variance, which is about four times that of the zoo.

    Seeds 0-99 are the development set. Seeds 100-199 are sealed: score them in aggregate, once
    per phase, and never look at one of them.
    """
    drawn, events = random_packets(seed, days=days)
    packets = lean_packets(drawn, events, seed, sd=tilt_sd)
    grid = Grid(days, res, dt_hours)
    rms = float(np.random.default_rng([seed, 1]).uniform(3.0, 6.0))
    noise = red_noise(grid.hours, grid.abs_lat, grid.lon, rms=rms, seed=seed,
                      spectrum=ZOO_NOISE_SPECTRUM, memory_hours=ZOO_NOISE_MEMORY_HOURS)
    scene = compose(f"zoo/{seed}", packets, grid, background=noise, events=events)
    scene.meta["noise_rms"] = rms
    scene.meta["tilts"] = {str(p.packet_id): round(p.stated["tilt"], 1) for p in packets}
    return scene
