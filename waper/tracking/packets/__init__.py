"""Packet tracks: wave packets followed as maxima of an amplitude field.

``amplitude`` turns ``v`` into an amplitude field, ``markers`` finds its persistent maxima and
their basins, ``linking`` joins them in time, and ``tracker`` runs the three for a
:class:`~waper.interface.api.WaperConfig`. See ``superpowers/plans/design/tracking_reset_plan.md``.
"""

from .tracker import PacketTracks, track_packets

__all__ = ["PacketTracks", "track_packets"]
