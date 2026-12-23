"""The metrics of tracking_reset_plan.md §5.3.

``score`` returns plain numbers. A metric with nothing to measure is ``None``, never 0 or 1.
Keys starting with ``_`` are the counts that :func:`pool` adds up over scenes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from waper.synthetic.packets import deg_per_hour, wrap180
from waper.synthetic.truth import Truth

from .matching import LAT_GATE_DEG, great_circle_km, match, scored_rows
from .trackset import TrackSet

EVENT_TOLERANCE = pd.Timedelta(hours=12)
#: Fastest believable packet; a faster step is a jump (plan §4.2, ``link_vmax``).
V_MAX_MS = 60.0
#: Speed errors are relative to the true speed, but never to less than this, so that the
#: stationary envelope of S05 has a finite one.
SPEED_FLOOR_MS = 10.0
MIN_STEPS_FOR_SPEED = 5


def _hours(times: pd.Series) -> np.ndarray:
    return ((times - times.iloc[0]) / pd.Timedelta(hours=1)).to_numpy(float)


def _speed_ms(times: pd.Series, lon: pd.Series, lat: pd.Series) -> float:
    """Least-squares slope of the unwrapped longitude, in m/s at the mean latitude."""
    unwrapped = np.rad2deg(np.unwrap(np.deg2rad(lon.to_numpy(float))))
    slope = np.polyfit(_hours(times), unwrapped, 1)[0]
    return float(slope / deg_per_hour(1.0, float(lat.mean())))


def _ratio(a: float, b: float) -> float | None:
    return float(a) / float(b) if b else None


def _identity_true_positives(gated: pd.DataFrame) -> int:
    """Steps kept by the best one-to-one assignment of tracks to packets over the whole scene."""
    if gated.empty:
        return 0
    counts = gated.groupby(["packet_id", "track_id"]).size().unstack(fill_value=0).to_numpy()
    i, j = linear_sum_assignment(-counts)
    return int(counts[i, j].sum())


def _welded_tracks(pairs: pd.DataFrame, events: pd.DataFrame) -> int:
    """Tracks that move from one packet to another where no true merge or split joins the two."""
    joins = events[events.kind.isin(["merge", "split"])]
    welded = 0
    for _, steps in pairs.sort_values("time").groupby("track_id"):
        packet, time = steps.packet_id.to_numpy(), steps.time.to_numpy()
        for n in np.nonzero(packet[1:] != packet[:-1])[0]:
            pair = {packet[n], packet[n + 1]}
            excused = any(
                {e.packet_id, e.other_packet_id} == pair
                and time[n] - EVENT_TOLERANCE <= e.time <= time[n + 1] + EVENT_TOLERANCE
                for e in joins.itertuples()
            )
            if not excused:
                welded += 1
                break
    return welded


def _event_hits(truth: Truth, tracks: TrackSet, pairs: pd.DataFrame) -> tuple[int, int, int]:
    """(matched, true, tracked) merges and splits.

    Two events match if they are of the same kind, within 12 h, and one of the tracks involved
    was ever matched to one of the packets involved.
    """
    true = truth.events[truth.events.kind.isin(["merge", "split"])]
    told = tracks.events[tracks.events.kind.isin(["merge", "split"])]
    if true.empty or told.empty:
        return 0, len(true), len(told)
    packets_of = pairs.groupby("track_id").packet_id.agg(set).to_dict()
    cost = np.full((len(true), len(told)), 1e6)
    for i, e in enumerate(true.itertuples()):
        for j, t in enumerate(told.itertuples()):
            near = abs(e.time - pd.Timestamp(t.time))
            seen = packets_of.get(t.track_id, set()) | packets_of.get(t.other_track_id, set())
            if e.kind == t.kind and near <= EVENT_TOLERANCE and seen & {
                e.packet_id, e.other_packet_id
            }:
                cost[i, j] = near / pd.Timedelta(hours=1)
    i, j = linear_sum_assignment(cost)
    return int((cost[i, j] < 1e6).sum()), len(true), len(told)


def jump_counts(tracks: TrackSet, v_max: float = V_MAX_MS) -> tuple[int, int]:
    """(steps faster than ``v_max``, all steps from one time to the next). Needs no truth."""
    s = tracks.steps
    if len(s) < 2:
        return 0, 0
    a, b = s.iloc[:-1].reset_index(drop=True), s.iloc[1:].reset_index(drop=True)
    same = a.track_id == b.track_id
    km = great_circle_km(a.lon, a.lat, b.lon, b.lat)
    seconds = (b.time - a.time) / pd.Timedelta(seconds=1)
    return int((same & (km * 1000.0 > v_max * seconds)).sum()), int(same.sum())


def durations_hours(tracks: TrackSet) -> np.ndarray:
    """First to last step of every track, in hours."""
    if tracks.steps.empty:
        return np.array([])
    t = tracks.steps.groupby("track_id").time.agg(["min", "max"])
    return ((t["max"] - t["min"]) / pd.Timedelta(hours=1)).to_numpy(float)


def _span_counts(truth: Truth, tracks: TrackSet) -> tuple[int, int] | None:
    """(steps whose extent holds two or more scored packet centres, steps with any).

    The latitude gate of the matching is added to the extent, which is that of the graph nodes and
    has no height when they lie on one grid row.
    """
    if not tracks.has_extent:
        return None
    centres = truth.packets[scored_rows(truth)][["time", "lon_c", "lat_c"]]
    both = tracks.steps.reset_index(names="step").merge(centres, on="time")
    inside = (
        ((both.lon_c - both.lon_west) % 360.0 <= both.lon_east - both.lon_west)
        & (both.lat_c >= both.lat_south - LAT_GATE_DEG)
        & (both.lat_c <= both.lat_north + LAT_GATE_DEG)
    )
    held = both[inside].groupby("step").size()
    return int((held >= 2).sum()), len(held)


def _kinematics(truth: Truth, tracks: TrackSet, pairs: pd.DataFrame) -> dict[str, list[float]]:
    """Errors of the track that covers most of each packet, one entry per packet."""
    out: dict[str, list[float]] = {
        k: [] for k in ("cg", "cg_rel", "cp", "lon_sq", "genesis", "lysis")
    }
    genesis = truth.events[truth.events.kind == "genesis"].set_index("packet_id").time
    lysis = truth.events[truth.events.kind == "lysis"].set_index("packet_id").time
    spans = tracks.steps.groupby("track_id").time.agg(["min", "max"])
    for packet, mine in pairs[pairs.scored].groupby("packet_id"):
        best = mine.track_id.value_counts().idxmax()
        rows = mine[mine.track_id == best].sort_values("time")
        out["lon_sq"] += list(np.square(wrap180(rows.lon - rows.lon_c)))
        if len(rows) >= MIN_STEPS_FOR_SPEED:
            true = _speed_ms(rows.time, rows.lon_c, rows.lat_c)
            error = _speed_ms(rows.time, rows.lon, rows.lat_c) - true
            out["cg"].append(error)
            out["cg_rel"].append(abs(error) / max(abs(true), SPEED_FLOOR_MS))
        if packet in genesis.index:
            out["genesis"].append((spans["min"][best] - genesis[packet]) / pd.Timedelta(hours=1))
        if packet in lysis.index:
            out["lysis"].append((spans["max"][best] - lysis[packet]) / pd.Timedelta(hours=1))
        if tracks.lineages is not None:
            told = _mean_phase_speed(tracks.lineages[tracks.lineages.track_id == best])
            true_cp = _mean_phase_speed(truth.lineages[truth.lineages.packet_id == packet])
            if told is not None and true_cp is not None:
                out["cp"].append(told - true_cp)
    return out


def _mean_phase_speed(lineages: pd.DataFrame) -> float | None:
    speeds = [
        _speed_ms(g.time, g.lon, g.lat)
        for _, g in lineages.groupby("lineage_id")
        if len(g) >= MIN_STEPS_FOR_SPEED
    ]
    return float(np.mean(speeds)) if speeds else None


def _derive(c: dict[str, Any]) -> dict[str, Any]:
    """Turn counts into metrics."""
    def mean(x: Sequence[float]) -> float | None:
        return float(np.mean(x)) if len(x) else None

    def largest(x: Sequence[float]) -> float | None:
        return float(max(x, key=abs)) if len(x) else None

    out: dict[str, Any] = {
        "recall": _ratio(c["matched"], c["truth_steps"]),
        "precision": _ratio(c["matched"], c["track_steps"]),
        "idf1": _ratio(2 * c["idtp"], c["truth_steps"] + c["track_steps"])
        if c["truth_steps"] else None,
        "fragmentation": c["fragments"] if c["truth_packets"] else None,
        "id_switches": c["switches"] if c["truth_packets"] else None,
        "weld_rate": _ratio(c["welded"], c["matched_tracks"]),
        "span_rate": None if c["spans"] is None else _ratio(c["spans"], c["held_steps"]),
        "track_pod": _ratio(c["detected"], c["truth_packets"]),
        "track_far": _ratio(c["false_tracks"], c["n_tracks"]),
        "event_f1": _ratio(2 * c["event_hits"], c["events_true"] + c["events_told"]),
        "jump_fraction": _ratio(c["jumps"], c["links"]),
        "c_g_error_ms": largest(c["cg"]),
        "c_g_rel_error": largest(c["cg_rel"]),
        "c_p_error_ms": largest(c["cp"]),
        "centre_rmse_deg": None if not c["lon_sq"] else float(np.sqrt(np.mean(c["lon_sq"]))),
        "genesis_error_h": mean(c["genesis"]),
        "lysis_error_h": mean(c["lysis"]),
        "n_truth": c["truth_packets"],
        "n_missed": c["missed"],
        "n_tracks": c["n_tracks"],
        "tracks_ge_48h": int(sum(d >= 48.0 for d in c["durations"])),
        "longest_h": float(max(c["durations"])) if c["durations"] else None,
    }
    out.update({f"_{k}": v for k, v in c.items()})
    return out


def score(truth: Truth, tracks: TrackSet) -> dict[str, Any]:
    """Score one tracker run on one scene.

    ``fragmentation`` is the number of surplus track ids summed over packets (0 is perfect).
    ``weld_rate`` is the share of matched tracks that pass from one packet to another without a
    true merge or split between them within 12 h. ``span_rate`` is the share of tracker steps
    whose *extent* holds two or more packet centres at once: a weld inside one timestep, which
    ``weld_rate`` cannot see because a centre matches at most one packet. Speed errors are those
    of the worst packet.
    """
    scored = truth.packets[scored_rows(truth)]
    m = match(truth, tracks)
    pairs = m.pairs[m.pairs.scored]
    per_packet = scored.groupby("packet_id").size()
    ids = pairs.groupby("packet_id").track_id.nunique()

    switches = 0
    for _, g in pairs.sort_values("time").groupby("packet_id"):
        t = g.track_id.to_numpy()
        switches += int((t[1:] != t[:-1]).sum())
    best = pairs.groupby(["packet_id", "track_id"]).size().groupby("packet_id").max()
    share = (best / per_packet).dropna()

    steps_per_track = tracks.steps.groupby("track_id").size()
    inside = m.gated.drop_duplicates("step").groupby("track_id").size()
    inside_share = inside.reindex(steps_per_track.index, fill_value=0) / steps_per_track

    hits, true_events, told_events = _event_hits(truth, tracks, m.pairs)
    jumps, links = jump_counts(tracks)
    spans = _span_counts(truth, tracks)
    counts: dict[str, Any] = {
        "truth_steps": len(scored),
        "track_steps": len(tracks.steps) - len(m.ignored_steps),
        "matched": len(pairs),
        "idtp": _identity_true_positives(m.gated[m.gated.scored]),
        "truth_packets": len(per_packet),
        "missed": int(len(per_packet) - len(ids)),
        "fragments": int((ids - 1).sum()),
        "switches": switches,
        "welded": _welded_tracks(pairs, truth.events),
        "matched_tracks": int(pairs.track_id.nunique()),
        "detected": int((share >= 0.5).sum()),
        "false_tracks": int((inside_share < 0.5).sum()),
        "n_tracks": len(steps_per_track),
        "event_hits": hits, "events_true": true_events, "events_told": told_events,
        "jumps": jumps, "links": links,
        "spans": None if spans is None else spans[0],
        "held_steps": None if spans is None else spans[1],
        "durations": [float(d) for d in durations_hours(tracks)],
        **{k: [float(x) for x in v] for k, v in _kinematics(truth, tracks, m.pairs).items()},
    }
    return _derive(counts)


def pool(scores: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Combine scenes by adding their counts, so that long scenes weigh more than short ones."""
    counted = [{k[1:]: v for k, v in s.items() if k.startswith("_")} for s in scores]
    if not counted:
        raise ValueError("nothing to pool")
    total: dict[str, Any] = {}
    for key in counted[0]:
        values = [c[key] for c in counted if c[key] is not None]
        if not values:
            total[key] = None
        elif isinstance(values[0], list):
            total[key] = [x for v in values for x in v]
        else:
            total[key] = sum(values)
    return _derive(total)
