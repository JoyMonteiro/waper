# 2026-12-24 — does the crest–trough graph link the peaks Joy reads as one wavetrain?

## Question

Joy read 11 total-band tracks of 12–18 November 2024 as 4 objects (`2026-12-24-november-judgement.md`, finding 3), and the depth of the valley
between two peaks does not reproduce that. Joy: *"this is the reason we though of combining envelope and graph based representations"*.
The plan uses the graph for anatomy only, and its optional cut C6 removes graph edges between two peaks. Here the same edges are read the
other way: as evidence that two peaks belong to one wavetrain. The envelope still says what a peak is.

## Rules, written before the graph was run on this week (Joy's groups were known)

- **Graph:** `_identify_rwps` as it is, 20–80°N, node threshold 20 m/s, every 3 h. Main edge threshold 0.02 m/s per km, the operating
  point of the 2026-03-21 audit; the default, 3e-5, prunes almost nothing. Beside it: 3e-5, 0.01, 0.015, 0.025, 0.03.
- **Attachment (C4):** a node belongs to the total-band peak whose basin it lies in, or to none.
- **Two peaks are linked at an hour** if one identified path has a node in both basins (main). Beside it: a single edge joins the two
  basins; both are in one connected component.
- **Two tracks are linked** if that holds for at least half of the hours at which both exist (at least 12 h).
- **Score:** the mean of the share of same-group pairs that are linked and the share of different-group pairs that are not. 0.5 is what linking all or
  nothing gives. Valley depth is scored in the same way at its best threshold, which favours it.
- **Supported** if the main rule reaches 0.8 and beats valley depth; otherwise not.
- Groups are also formed by chaining links, and compared with Joy's.
- Exploration on one week with known groups. Nothing in the package changes, and strengths are not printed.

## Artifacts

`PYTHONPATH=.:scripts python scripts/november_graph_links.py OUTDIR` and `scripts/fig_november_graph.py OUTDIR`;
`datasets/figures/2026-12-24-november/{graph_links.txt,graph_links.csv,graph.png}` (git-ignored).

## Findings

**1. The main rule fails.** 45 pairs of tracks, 14 of them in one group.

| Tracks linked for at least half of their shared hours | same group | different groups | score (≥ 0.8) | groups by chaining |
|---|---|---|---|---|
| one path holds both (main) | 0.36 | 0.03 | 0.66 | 2-3-4-5-7-8-9, 13, 10, 11, 15 |
| a single edge joins them | 0.43 | 0.06 | 0.68 | 2-3-4-5-7-8-9, 13, 10, 11, 15 |
| one connected component | 0.79 | 0.32 | 0.73 | 2-3-4-5-7-8-9-10-13, 11, 15 |
| valley shallower than 30% (its best) | 0.57 | 0.32 | 0.62 | 2-3-4-5-7-8-9-10-13, 11, 15 |
| Joy | 1 | 0 | 1 | 2-3-7-8-9-13, 4-5, 10-11, 15 |

The low score of an edge has a plain reason: it can only join neighbours, and most pairs of a long train are not neighbours, so the
chained groups are the fairer comparison. That was not the rule. From 3e-5 to 0.02 the edge threshold changes little; at 0.03 the graph falls apart.

**2. The chained edges differ from Joy's groups in three places (measurement).**

- 4–5 is joined to the long train, through 3–4 and 4–7. These are the only 2 of the 31 different-group pairs that an edge links.
- 13 is missed narrowly: an edge joins 9 and 13 in 45% of their hours.
- 10–11 is not found. Hardly any hour has a node of the graph in the basin of 11, because no crest–trough pair there reaches 20 m/s. A graph
  link needs crests that pass the node threshold on both sides.

**3. Two of the three are a matter of time (post hoc).** Share of shared hours in which an edge joins two peaks, by day:

| | 12 | 13 | 14 | 15 | 16 | 17 | 18 Nov |
|---|---|---|---|---|---|---|---|
| 3–4 | 0.50 | 0.75 | 0.00 | | | | |
| 4–7 | 0.67 | 0.83 | 0.50 | 0.60 | | | |
| 4–8 | | 0.67 | 0.25 | 0.00 | 0.12 | | |
| 4–5 | 0.75 | 0.25 | 0.88 | 0.62 | 0.75 | | |
| 9–13 | | | | | 0.00 | 0.38 | 0.75 |

13 joins late, as Joy described. 4 hangs on the long train on 12–13 November and mostly on 5 afterwards. Whether 4 did belong to the
train at first is for Joy to say (`graph.png`, 13 November). One label per track for its whole life cannot express either case.

## Limits

- One week, one reader, groups known beforehand. Links of single hours flicker: the best neighbours are joined in 84% of the hours.
- The threshold of half the hours, and 3 h sampling, were not varied.

## Decisions

None.

## Next

- If 4 did belong to the train at first, the graph's links by the hour agree with Joy except for 10–11. Then: a wavetrain label per hour, built
  from edges between basins with memory over about a day, tested on a week whose groups Joy reads before seeing the links.
- C6 as written removes exactly these edges. It stays off by default; whether to keep it at all should be reconsidered.
