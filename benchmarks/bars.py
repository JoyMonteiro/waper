"""The acceptance bars of tracking_reset_plan.md §6, and Gate G1.

Fixed when the plan was approved. A missed bar is recorded as a result; it is never a reason to
edit this file.

Amended by Joy's decisions at Gate G1 (2026-12-23): S13 and S16 also need every packet to be
found, that is, matched by some track in at least one scored step. A weld rate of 0 alone could be
met by missing the packets. S19 and S29 had no bar; S19 now has those of the zoo and S29 that of
S01.
"""

from __future__ import annotations

from typing import Any

SPEED_BAR = 0.10
CENTRE_BAR_DEG = 5.0
TWIN_BAR = 0.02
TWIN_METRICS = ("recall", "precision", "idf1", "track_pod", "weld_rate")
METAMORPHIC_BAR = {"synthetic": 0.95, "real": 0.85}
JUMP_BAR_REAL = 0.02
ZOO_BARS = {"idf1": 0.85, "track_pod": 0.90, "track_far": 0.20}

ONE_TRACK = {"S01", "S02", "S03", "S04", "S05", "S06", "S09", "S10", "S11", "S29"}
UNBROKEN = {"S20", "S21", "S22", "S24", "S25"}


def zoo_bars(m: dict[str, Any]) -> dict[str, bool]:
    """The bars of the zoo, for pooled seeds and for the crowded scene S19."""
    return {k: m[k] is not None and (m[k] <= bar if k == "track_far" else m[k] >= bar)
            for k, bar in ZOO_BARS.items()}


def _whole(m: dict[str, Any]) -> dict[str, bool]:
    return {"found": m["n_missed"] == 0, "fragmentation 0": m["fragmentation"] == 0,
            "weld 0": m["weld_rate"] == 0}


def _one_track(m: dict[str, Any]) -> dict[str, bool]:
    speed, centre = m["c_g_rel_error"], m["centre_rmse_deg"]
    return {
        **_whole(m),
        "one track per packet": m["n_tracks"] == m["n_truth"],
        "c_g within 10%": speed is not None and speed <= SPEED_BAR,
        "centre within 5 deg": centre is not None and centre <= CENTRE_BAR_DEG,
    }


def _same(m: dict[str, Any], twin: dict[str, Any]) -> dict[str, bool]:
    out = {}
    for key in TWIN_METRICS:
        a, b = m[key], twin[key]
        out[f"{key} as twin"] = a == b if a is None or b is None else abs(a - b) <= TWIN_BAR
    return out


def check(scene: str, m: dict[str, Any], twin: dict[str, Any] | None = None) -> dict[str, Any]:
    """Judge one scene.

    Args:
        scene: ``"S01/default"``: scenario and variant.
        m: Its metrics, or ``{"error": message}`` if the tracker raised.
        twin: Metrics of the scene it must agree with, for S31 and S33-S35.

    Returns:
        ``passed`` (``None`` where §6 sets no bar) and the outcome of each part.
    """
    name, variant = scene.split("/")
    parts: dict[str, bool] = {}
    if "error" in m:
        # "irregular time axes fail loudly or are bridged" (S35)
        parts = {"fails loudly" if scene == "S35/duplicated" else "ran": scene == "S35/duplicated"}
    elif name in ONE_TRACK or name == "S32":  # S32 has no twin; it is one plain packet
        parts = _one_track(m)
    elif name == "S07":
        parts = {"found": m["n_missed"] == 0, "fragmentation 0": m["fragmentation"] == 0,
                 "no id switches": m["id_switches"] == 0}
    elif name == "S13":
        sep, valley = float(variant.split("_")[1]), float(variant.split("_")[3])
        if sep >= 1.5 and valley >= 50:
            parts = {"found": m["n_missed"] == 0, "weld 0": m["weld_rate"] == 0}
    elif name in ("S14", "S15"):
        parts = {"event within 12 h": m["event_f1"] == 1.0,
                 "no extra tracks": m["n_tracks"] <= m["n_truth"]}
    elif name == "S16":
        parts = {"found": m["n_missed"] == 0, "weld 0": m["weld_rate"] == 0}
    elif name == "S18":
        parts = {**_whole(m), "no id switches": m["id_switches"] == 0}
    elif name == "S19":
        parts = zoo_bars(m)
    elif name in UNBROKEN:
        parts = _whole(m)
    elif scene == "S27/rms_5":
        parts = {"no track of 48 h": m["tracks_ge_48h"] == 0}
    elif twin is not None:
        parts = {"twin ran": False} if "error" in twin else _same(m, twin)
    return {"passed": all(parts.values()) if parts else None, "parts": parts}


def gate_g1(scenes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Gate G1: the suite fails the tracker known to be broken.

    The legacy tracker must have a non-zero weld rate in at least one variant of S13 and
    non-zero fragmentation in at least one variant of S07. If it does not, the scenarios are too
    easy and are hardened before anything else happens.
    """
    welds = {k: m.get("weld_rate") for k, m in scenes.items() if k.startswith("S13/")}
    frags = {k: m.get("fragmentation") for k, m in scenes.items() if k.startswith("S07/")}
    return {"passed": any(v for v in welds.values()) and any(v for v in frags.values()),
            "S13 weld rate": welds, "S07 fragmentation": frags}
