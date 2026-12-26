"""The catalogue: complete, frozen, valid, and each scenario poses the problem it claims to."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from waper.synthetic.packets import wrap180
from waper.synthetic.scenarios import (
    CATALOGUE,
    build,
    catalogue_as_dict,
    lean_packets,
    random_packets,
    random_scene,
)
from waper.synthetic.scene import to_time

FROZEN = Path(__file__).parents[2] / "benchmarks" / "scenarios.yaml"
ALL = [(s, v) for s, spec in CATALOGUE.items() for v in spec.variants]
FINE = [(s, v) for s, v in ALL if s == "S34" and v != "2.5deg_6h"]


def _hour(t):
    return (np.datetime64(t) - to_time(0)) / np.timedelta64(1, "h")


def test_catalogue_is_complete():
    assert list(CATALOGUE) == [f"S{i:02d}" for i in range(1, 36)]
    assert {s.kind for s in CATALOGUE.values()} == {"P", "C", "X"}


def test_frozen_yaml_matches_the_code():
    """Changing a scenario after a baseline exists must be a visible act."""
    assert yaml.safe_load(FROZEN.read_text()) == catalogue_as_dict()


@pytest.mark.parametrize("name,variant", [x for x in ALL if x not in FINE])
def test_every_scene_builds_with_valid_truth(name, variant):
    scene = build(name, variant)
    scene.truth.validate()
    assert np.isfinite(scene.v.values).all()
    # the regular zonal Gaussian envelope must fit inside the field that was drawn
    p = scene.truth.packets
    if len(p):
        assert np.abs(scene.v.values).max() > 0.4 * p.amplitude.max()


@pytest.mark.slow
@pytest.mark.parametrize("name,variant", FINE)
def test_fine_scenes_build(name, variant):
    build(name, variant).truth.validate()


def test_twins_exist():
    for spec in CATALOGUE.values():
        for variant, twin in spec.twins.items():
            other, other_variant = twin.split("/")
            assert variant in spec.variants and other_variant in CATALOGUE[other].variants


@pytest.mark.parametrize("name", ["S01", "S07", "S27", "S30"])
def test_scenes_are_deterministic(name):
    v = next(iter(CATALOGUE[name].variants))
    np.testing.assert_array_equal(build(name, v).v, build(name, v).v)


def test_flicker_drops_nodes_but_not_the_packet():
    for variant, params in CATALOGUE["S07"].variants.items():
        scene = build("S07", variant)
        assert (scene.truth.packets.amplitude == scene.truth.packets.amplitude.iloc[0]).all()
        # "up to half the nodes below node_pruning_threshold at any step" (plan §6)
        assert scene.meta["max_share_below_20"] <= 0.5
        if params["depth"] == 0:
            assert scene.meta["max_share_below_20"] == 0
        if params["depth"] >= 0.6:
            assert scene.meta["max_share_below_20"] > 0


def test_flicker_can_separate_the_surviving_crests():
    """Some step must leave no two neighbouring crests above 20 m/s, or a path never breaks."""
    broken = 0
    for variant, params in CATALOGUE["S07"].variants.items():
        lin = build("S07", variant).truth.lineages
        strong = lin[lin.signed_amplitude.abs() >= 20]
        number = strong.lineage_id.str.split(":").str[1].astype(int)
        pairs = number.groupby(strong.time).agg(lambda n: (np.diff(np.sort(n)) == 1).any())
        broken += int((~pairs).any())
        if params["depth"] == 0:
            assert pairs.all()
    assert broken >= 3


def test_fade_lasts_as_long_as_it_says():
    for variant, params in CATALOGUE["S08"].variants.items():
        amp = build("S08", variant, dt_hours=1.0).truth.packets.amplitude
        assert (amp < 20).sum() == pytest.approx(params["fade_hours"], abs=1.01)


def test_two_packets_have_the_stated_separation_and_valley():
    for variant, params in CATALOGUE["S13"].variants.items():
        scene = build("S13", variant)
        t0 = scene.truth.packets.time.min()
        p = scene.truth.packets[scene.truth.packets.time == t0]
        gap = np.ptp(p.lon_c)
        assert gap == pytest.approx(params["separation"] * 2 * p.half_width_deg.iloc[0])
        assert scene.meta["valley_depth"] == pytest.approx(params["valley_depth"], abs=0.02)


@pytest.mark.parametrize("name,kind", [("S14", "merge"), ("S15", "split")])
def test_merge_and_split_happen_once_inside_the_scene(name, kind):
    scene = build(name)
    events = scene.truth.events
    assert (events.kind == kind).sum() == 1
    row = events[events.kind == kind].iloc[0]
    assert 24 < _hour(row.time) < _hour(scene.v.time.values[-1]) - 24
    # the named survivor or parent is the stronger packet and exists on both sides
    amp = scene.truth.packets.groupby("packet_id").amplitude.max()
    assert amp[row.other_packet_id] > amp[row.packet_id]
    other = scene.truth.packets[scene.truth.packets.packet_id == row.other_packet_id]
    assert other.time.min() < row.time < other.time.max()


def test_noise_scene_has_no_packets_and_lasts_sixty_days():
    scene = build("S27")
    assert len(scene.truth.packets) == 0
    assert _hour(scene.v.time.values[-1]) == 60 * 24


def test_zoo_is_within_its_ranges_and_reproducible():
    counts, kinds = [], []
    for seed in range(20):
        packets, _ = random_packets(seed)
        scene = random_scene(seed)
        p = scene.truth.packets
        counts.append(p.packet_id.nunique())
        kinds += list(scene.truth.events.kind)
        assert p.half_width_deg.between(10, 50).all()  # a packet tilted by 60 degrees is half as long
        assert p.amplitude.max() <= 50
        assert all(15 <= q.stated["c_g"] <= 35 or q.stated.get("merges") for q in packets)
        assert all(2 <= q.stated["days"] <= 10 for q in packets)
    assert min(counts) >= 2 and max(counts) <= 6 and len(set(counts)) > 2
    assert "merge" in kinds
    np.testing.assert_array_equal(random_scene(5).v, random_scene(5).v)


def test_zoo_has_the_zonal_spectrum_of_era5():
    """Shares of the variance at 20-80N, ERA5 April-December 2024 (scripts/calibrate_zoo_noise.py)."""
    power = np.zeros(73)
    for seed in range(40):
        v = random_scene(seed).v.sel(latitude=slice(80, 20))
        area = np.cos(np.deg2rad(v.latitude.values))
        power += np.einsum("tyk,y->k", np.abs(np.fft.rfft(v.values, axis=-1)) ** 2, area)
    share = power[1:16] / power[1:16].sum()
    assert share[:3].sum() == pytest.approx(0.19, abs=0.04)
    assert share[3:8].sum() == pytest.approx(0.57, abs=0.05)
    assert share[9:].sum() == pytest.approx(0.18, abs=0.03)


def test_zoo_packets_lean_poleward_and_equatorward_and_are_otherwise_unchanged():
    angles = []
    for seed in range(40):
        upright, events = random_packets(seed)
        leaning = lean_packets(upright, events, seed, sd=30.0)
        merging = {i for _, _, *pair in events for i in pair}
        for a, b in zip(upright, leaning, strict=True):
            angle = b.stated["tilt"]
            angles.append(angle)
            assert abs(angle) <= 60 and (a.packet_id not in merging or angle == 0)
            assert (a.lon0, a.lat0, a.c_g, a.c_p, a.phase0) == (b.lon0, b.lat0, b.c_g, b.c_p, b.phase0)
            assert b.half_width == pytest.approx(a.half_width * np.cos(np.deg2rad(angle)))
            end = a.half_width * np.cos(np.deg2rad(a.lat0)) * np.sin(np.deg2rad(angle))
            assert 14.9 <= a.lat0 + end <= 80.1 and 14.9 <= a.lat0 - end <= 80.1
    angles = np.array(angles)
    assert (angles > 10).sum() > 20 and (angles < -10).sum() > 20
    scene = random_scene(3)
    assert set(scene.meta["tilts"]) == {str(i) for i in scene.truth.packets.packet_id.unique()}


@pytest.mark.parametrize("angle", [-50.0, 0.0, 35.0])
def test_a_leaning_packet_has_its_axis_and_wavevector_at_the_stated_angle(angle):
    pytest.importorskip("shtns")
    from waper.tracking.packets.amplitude import Monogenic

    one = next(p for p in random_packets(0)[0])
    one = replace(one, lon0=180.0, lat0=45.0, c_g=0.0, c_p=0.0, amplitude=30.0, half_width=30.0,
                  lat_half=8.0, wavenumber=7.0, phase0=90.0)  # v = 0 at the centre
    (packet,) = lean_packets([one], [], 0, angles=[angle])
    lat, lon = np.arange(89.5, 0, -1.0), np.arange(360.0)
    v = xr.DataArray(packet.render(np.array([0.0]), lat, lon), dims=("time", "latitude", "longitude"),
                     coords={"time": [np.datetime64("2000-01-01", "ns")], "latitude": lat,
                             "longitude": lon})
    at_centre = Monogenic().orientation(v).sel(latitude=45.5, longitude=180.0).item()
    assert at_centre == pytest.approx(angle, abs=6.0)
    arc, squeeze = 30.0 * np.cos(np.deg2rad(45.0)), np.cos(np.deg2rad(45.0))
    for side in (-1, 1):  # the envelope halves 30 degrees of longitude away, measured along the axis
        x = 180.0 + side * arc * np.cos(np.deg2rad(angle)) / squeeze
        y = 45.0 + side * arc * np.sin(np.deg2rad(angle))
        half = packet.envelope(np.array([0.0]), np.array([y]), np.array([x])).item()
        assert half == pytest.approx(15.0, abs=0.1)


def test_zoo_packets_are_either_apart_or_declared_to_merge():
    for seed in range(20):
        scene = random_scene(seed)
        p, e = scene.truth.packets, scene.truth.events
        merging = {frozenset(x) for x in e[e.kind == "merge"][["packet_id", "other_packet_id"]]
                   .to_numpy().tolist()}
        for _, now in p.groupby("time"):
            rows = list(now.itertuples())
            for i, a in enumerate(rows):
                for b in rows[i + 1:]:
                    if frozenset((a.packet_id, b.packet_id)) in merging:
                        continue
                    apart = abs(wrap180(a.lon_c - b.lon_c)) >= 1.4 * (a.half_width_deg + b.half_width_deg)
                    assert apart or abs(a.lat_c - b.lat_c) >= 25
