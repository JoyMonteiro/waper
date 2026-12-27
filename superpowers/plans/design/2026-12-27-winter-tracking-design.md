# Tracking the energy through one stormy winter

**Status:** draft for Joy, 2026-12-27. Nothing has been run. A trial in `scripts/`; the package, its defaults and Gate G2 stay as they are.

**Idea.** Cut away weak envelope first. Follow every peak that is left, hour by hour, and only as far as energy can travel. Write down what each piece touched when it ended. Join pieces at the end, never while following.

**Data.** December 2013 to February 2014, u and v at 300 hPa, hourly, 0.25 degrees. **December sets every number below. January and February are run once, frozen.**

## Steps

1. **Envelope,** every hour, without T21 and without the 24 h mean. Zimin along latitude circles, monogenic, and, if Joy agrees, Zimin along the flow (Souders' version; flow = 28-day mean of u and v).
2. **Cut.** One value per envelope: the one that leaves the most separate regions in December. Lower, regions grow together; higher, packets are lost. This is close to section 3.1 of Valsangkar et al. In December 2013 it gives **20 m/s for Zimin and
   24 m/s for monogenic** (1 degree, 6-hourly). At today's 14 m/s one region circles the hemisphere.
3. **Pieces.** Every peak above the cut, however little it stands out, with the area that slopes up to it.
4. **Follow.** A piece continues as the nearest peak of the next hour, one to one, if that lies within **150 km** (42 m/s). Otherwise it ends. It never jumps.
5. **Touch list.** When a piece ends or is born, note which piece holds its area, how much, and how deep the dip between them is. Nothing is dropped.
6. **Join, last.** A piece that never stood more than **one fixed height** above the dip to its neighbour, over its whole life, is folded into that neighbour. The height is read from the curve "number of tracks against height" for December, as in Pandey et
   al. All other touches stay on the list for a user or the GUI.
7. **Filters** on duration and distance come last and belong to the user.

**Three numbers in all:** the cut and the joining height come from curves, the 150 km from what energy can do.

## What is compared

Each envelope twice: **filter last** (above), and **smooth first** (T21 and 24 h mean, then steps 2 to 7).

## Tests on January and February

| Test | Now | Mark |
|---|---|---|
| **1. No impossible steps** after joining: over 6 h more than 500 km west or 1000 km north or south | 1.0% of steps by position, 3.4% to 4.2% in the two movies (October 2024) | at most 1% |
| **2. Speed.** 0 = ridges and troughs, 1 = energy, both measured in this winter | 0.77 Zimin, 0.17 monogenic by position (April-November 2024) | at least 0.75 |
| **3. Joy judges 40 joins,** drawn at random over envelopes, hidden labels, short clips for the phone: same packet or not? | not measured | at least 80% right |
| **4. Packets missed.** Joy marks the packets on 6 unlabelled weekly clips; how many have a track for at least half their life? | not measured | at least 80% |
| **5. Synthetic packets** | bars of the reset plan | unchanged |

The 1% and the two 80% are my judgement, not derived. Filter last is preferred only if it does better in tests 3 and 4. **Between envelopes nothing is decided from one winter** (Joy: 2-3 years).

## What could go wrong

- **Finer space may add little.** Both envelopes keep only long waves (zonal wavenumbers 3-11, or total wavenumbers 4-24). For the monogenic one 0.25 degrees gives nearly the same field as 1 degree, by construction. The gain should come from
  hourly steps without the 24 h mean. Checked first, on one day.
- **Too many missed at 20 m/s.** Souders et al. missed 7 of 15 packets at that cut, on an envelope that is lower than ours. Test 4 is there for this.
- **The speed limit only hides the problem** if the pieces cannot be joined again. Test 1 holds partly by construction; tests 3 and 4 do not.
- **Winter ends.** We hold only December to February, so the 28-day mean flow is one-sided in the first and last two weeks.

## Decisions for Joy

1. Lift rule 3 of the reset plan ("do not build the streamline transform") for this trial. I recommend it: Souders et al. left latitude circles because broad ridges split the envelope wrongly.
2. Accept or change the marks before anything runs.
