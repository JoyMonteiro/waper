# 2026-12-26 — can one energy rule carry a packet across a handover?

## Question

Our tracks follow single peaks. Averaged over tracked peaks, the energy fades within three days and a faint maximum appears about 5000 km downstream (`2026-12-26-energy-speed.md`). Joy: *"maybe we should
first reliably track the energy, and then see what looking at it together with the RWP field looks like?"* Is that handover real, and does one rule find it?

## Setup, written before the first run (`scripts/energy_links.py`)

**The rule.** *Packet B continues packet A if most of B's energy came from A.* When track B is born, the energy in its basin (squared amplitude × cos latitude) is traced back 24 h along the motion vectors. If at
least half of it lands in the basin of one track A, B continues A. It is a **handover** if A ends no later than 48 h after B's birth, a **branch** if A lives on. Nothing else: no distance, no age, no strength.

**The motion vectors.** At each place and time, the speed (eastward −20 to 40 m/s, northward −12 to 12 m/s, steps of 4) at which the squared amplitude 12 h earlier best matches that 12 h later, within a
Gaussian window of 10° of latitude and 15° of longitude (standard deviations). No wave theory, no track.

**What they must beat:** (i) a constant 12 m/s eastward (yesterday's energy speed), (ii) no motion, (iii) the tracker's present "split" (B's peak is born inside A's basin of 6 h before).

Same tracker as before (total band, 14 m/s floor, defaults), 6-hourly; births of tracks that live 24 h or more.

**A. Synthetic, with a known answer.** Waves with ERA5's own frequency, memory and variance per zonal wavenumber (35–60°N, April–November 2024) are started by separate random sources (3 a day, 30–65°N, 10° wide,
growing over 12 h) and add up linearly. So the energy each source has at each place is known. True share of B's energy that came from A = sum over sources of (the source's share of B at birth) × (the fraction of that
source's energy that was in A's basin 24 h before). The true parent is the track with the largest share, if that is at least half. 16 scenes of 30 days.
  - **A1:** at least 80% of the joins the rule makes are right.
  - **A2:** right minus wrong joins is larger than for (i), (ii) and (iii). If a simpler one does as well, the simpler one is used.

**B. ERA5, April–November 2024, against chance.**
  - **B1:** the share of births that get a parent is above the 97.5th percentile of the same trace landing on the basins of other days (5 to 25 days away, same month and hour).
  - **B2:** the downstream maximum of energy 72 h after a tracked peak (3500–8000 km east, 35–60°N) is above the 97.5th percentile of the same average around the same places on other days. No link is used.
  - **B3:** parents end within 48 h of the birth more often than the other tracks alive at that time (difference above zero in 97.5% of samples of whole months). If energy is handed over, the giver should fade.

The rule is used further only if A1, B1 and B3 hold. B2 says whether the patch in yesterday's figure is real.

A track that is born when its neighbour's basin is cut in two gets a parent by construction; that is what B1's chance level does not remove, and why B3 is needed.

## Findings

Not run yet.
