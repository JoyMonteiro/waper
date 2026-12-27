"""Truth tables of a synthetic scene, and the checks that make them trustworthy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Fraction either side of the detection level inside which a step is not scored.
DONT_CARE_FRACTION = 0.2

PACKET_COLUMNS = [
    "packet_id", "time", "lon_c", "lat_c", "half_width_deg", "lat_half_deg",
    "amplitude", "detectable", "dont_care",
]
LINEAGE_COLUMNS = ["lineage_id", "packet_id", "time", "lon", "lat", "signed_amplitude"]
EVENT_COLUMNS = ["time", "kind", "packet_id", "other_packet_id"]
EVENT_KINDS = ("genesis", "lysis", "merge", "split")


@dataclass
class Truth:
    """What is really in a scene.

    Attributes:
        packets: One row per packet and timestep. ``half_width_deg`` is the longitude
            distance at which the envelope halves. ``detectable`` is true above the scene's
            detection level; ``dont_care`` marks steps within 20% of it, which no metric
            rewards or penalises.
        lineages: One row per crest or trough and timestep, at the point where the carrier
            phase is a multiple of pi on the packet's axis.
        events: ``genesis``/``lysis`` are the times the amplitude crosses the detection
            level inside the scene. In a ``merge``, ``packet_id`` ends in ``other_packet_id``;
            in a ``split``, ``packet_id`` is born from ``other_packet_id``.
    """

    packets: pd.DataFrame
    lineages: pd.DataFrame
    events: pd.DataFrame

    def validate(self) -> None:
        """Raise ``ValueError`` if a table breaks the schema or time runs backwards."""
        for name, frame, columns in (
            ("packets", self.packets, PACKET_COLUMNS),
            ("lineages", self.lineages, LINEAGE_COLUMNS),
            ("events", self.events, EVENT_COLUMNS),
        ):
            if list(frame.columns) != columns:
                raise ValueError(f"{name}: columns {list(frame.columns)}, expected {columns}")
        for name, frame, key in (
            ("packets", self.packets, "packet_id"),
            ("lineages", self.lineages, "lineage_id"),
        ):
            for ident, group in frame.groupby(key, sort=False):
                if not group.time.is_monotonic_increasing or group.time.duplicated().any():
                    raise ValueError(f"{name}: time is not strictly increasing for {ident}")
        numeric = self.packets[["lon_c", "lat_c", "half_width_deg", "amplitude"]].to_numpy(float)
        if not np.isfinite(numeric).all():
            raise ValueError("packets: non-finite values")
        if not self.packets.lon_c.between(0, 360, inclusive="left").all():
            raise ValueError("packets: lon_c outside [0, 360)")
        if not set(self.events.kind) <= set(EVENT_KINDS):
            raise ValueError(f"events: unknown kind in {set(self.events.kind)}")
        known = set(self.packets.packet_id)
        named = set(self.events.packet_id) | set(self.events.other_packet_id.dropna())
        if not named <= known:
            raise ValueError(f"events: packets {named - known} are not in the packet table")
