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

## Artifacts

`datasets/figures/2026-12-26-energy-handover/` (git-ignored): `score.txt`, `why_*.txt`, `tracks_10.png`, one pickle per scene and month. `scripts/energy_links_why.py` and `scripts/fig_energy_tracks.py` were
written after the first results (post hoc).

## Findings

**The rule fails and is not used. The downstream patch is real, but the old packet usually lives on: the energy spreads downstream, it is not handed over.**

| Mark | Result | |
|---|---|---|
| A1: 80% of joins right | 9% (20 right, 205 wrong) | fails |
| A2: better than the simpler rules (right − wrong) | −185; constant speed −77, no motion −81, "split" −274 | fails |
| B1: ERA5 births with a parent above chance | 64% against 39% (97.5th percentile 44%) | passes |
| B2: downstream energy after 72 h above chance | 10.8% of the peak, 5250 km east; chance 97.5th percentile 6.5% | passes |
| B3: parents end sooner than others | 40% against 45% (difference −10 to 0) | fails |

- **Why it fails (synthetic waves).** Tracing says where B's energy *would have been*, not whether it *was there*. The rule nearly always names the track that gave the most (96% of joins), but that track gave a median of 7% of
  B's energy: new peaks mostly come from new sources and from waves that happen to add up. Only 20 of 446 births have a parent that gave half.
- **The failure does not hang on the strict answer (post hoc).** Calling a parent true from 25% of the energy, 39% of joins are right with vectors and 67% with a constant speed.
- **B1 alone would have misled.** A parent is easy to find because new peaks appear next to strong old ones: parents have a mean amplitude of 39 m/s, other tracks 31.
- **The patch (post hoc).** 48 h after a peak it lies 4250 km east (10% of the peak's energy), after 72 h 5250 km, that is 20–25 m/s from the peak; none of 200 random shifts is as large. After 96 h it is no longer
  distinguishable from chance. It is there when the track lives on for more than 72 h (11.9%, chance 8.3%). When the track ends within 48 h the sample is too small to tell (11.7%, chance 21.8%). In the synthetic waves
  the largest value is 4%, below chance, at the near edge of the window.
- **Overlay with the ridges and troughs** (`tracks_10.png`, 35–60°N, 9–23 October): by eye, many tracks stay with one ridge or trough for days; some cross to the next.
- **Conjecture.** The "energy" patch of a tracked peak is too short to be a packet: it falls to a fifth within 1000 km on either side, while a ridge and a trough together span about 4200 km at wavenumber 6–7. A peak of this
  field is then roughly one ridge or trough, and the patch downstream is the next member of the same wavetrain.

**Limits.** The number of synthetic sources (3 a day) was chosen, not measured; more or fewer would change how many births have a parent. The synthetic waves have 0.9 births a day against 1.1 in ERA5.

## Decisions

None by Joy yet. The rule stops here. Candidate for the do-not-retry register: naming a parent by tracing energy back from a new peak.

## Next

Test the conjecture on the 182 pairs Joy has judged: smooth the energy over about one wavelength and see whether the packets Joy joins fall into one patch and those kept apart do not.
