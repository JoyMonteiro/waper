"""Score a tracker and write a scorecard.

    python -m benchmarks.run --tracker legacy --suite synthetic
    python -m benchmarks.run --tracker legacy --suite metamorphic
    python -m benchmarks.run --tracker legacy --suite real-dev

writes ``benchmarks/results/<date>-<tracker>-<suite>.json`` and a markdown table beside it.

``--sealed-zoo`` adds zoo seeds 100-199. It is for one run per phase. Only their pooled score is
printed or written; no per-seed number leaves the worker's return value.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# one thread per worker process: the workers already fill the machine
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = Path(__file__).parent
DEV_SEEDS, SEALED_SEEDS = range(100), range(100, 200)
FAST_SEEDS = range(20)
METAMORPHIC_SCENES = ["S01/default", "S14/default", "S19/seed_1001",
                      *(f"zoo/{s}" for s in range(10))]
#: Development data only (plan §5.4). Label: file, start, end.
REAL_DEV = {
    "apr2011": ("datasets/forecast_bust_hourly.nc", "2011-04-12T00", "2011-04-18T23"),
    "jan2024": ("datasets/validation.nc", "2024-01-10T00", "2024-01-19T23"),
}


def make_tracker(name: str, config: str | None):
    """Build the tracker called ``name``, optionally from a config file."""
    if name == "legacy":
        from waper.evaluation.legacy import LegacyTracker, default_config
        from waper.interface.api import WaperConfig

        return LegacyTracker(WaperConfig.from_yaml(config) if config else default_config())
    raise SystemExit(f"unknown tracker {name!r}")


def _scene(label: str, **kw):
    from waper.synthetic.scenarios import build, random_scene

    name, variant = label.split("/")
    return random_scene(int(variant), **kw) if name == "zoo" else build(name, variant, **kw)


def _score(task) -> tuple[str, dict[str, Any]]:
    label, tracker_args = task
    warnings.filterwarnings("ignore")
    from waper.evaluation.metrics import score

    scene = _scene(label)
    try:
        tracker = make_tracker(*tracker_args)
        south = float(scene.v.latitude.max()) < 0
        tracks = (tracker.mirrored() if south else tracker).run(scene.v)
    except Exception:
        return label, {"error": traceback.format_exc(limit=-2)}
    return label, {**score(scene.truth, tracks), "meta": scene.meta}


def _metamorphic(task) -> tuple[str, dict[str, Any]]:
    (label, prop), tracker_args = task
    warnings.filterwarnings("ignore")
    from waper.evaluation.metamorphic import run_property

    # M2 needs a finer time axis than the scenes have, and M3 a finer grid
    kw = {"M2": {"dt_hours": 1.0}, "M3": {"res": 1.25}}.get(prop, {})
    return f"{prop} {label}", run_property(prop, make_tracker(*tracker_args), _scene(label, **kw).v)


def _real(task) -> tuple[str, dict[str, Any]]:
    label, tracker_args = task
    warnings.filterwarnings("ignore")
    from waper.evaluation.metrics import durations_hours, jump_counts
    from waper.io.fields import load_v

    path, start, end = REAL_DEV[label]
    v = load_v(HERE.parent / path, start=start, end=end)
    tracks = make_tracker(*tracker_args).run(v)
    jumps, links = jump_counts(tracks)
    hours = durations_hours(tracks)
    return label, {
        "n_steps": int(v.sizes["time"]), "n_tracks": int(hours.size),
        "tracks_ge_48h": int((hours >= 48).sum()),
        "longest_h": float(hours.max()) if hours.size else None,
        "jump_fraction": jumps / links if links else None, "links": links,
    }


def _public(m: dict[str, Any]) -> dict[str, Any]:
    return {k: round(v, 4) if isinstance(v, float) else v
            for k, v in m.items() if not k.startswith("_")}


def _provenance(tracker, args) -> dict[str, Any]:
    def git(*cmd):
        return subprocess.run(["git", *cmd], cwd=HERE.parent, capture_output=True, text=True,
                              check=True).stdout.strip()

    return {
        "date": dt.date.today().isoformat(), "commit": git("rev-parse", "HEAD"),
        "uncommitted_code": bool(git("status", "--porcelain", "--", "waper", "benchmarks/*.py",
                                     "benchmarks/scenarios.yaml")),
        "scenarios_sha256": hashlib.sha256((HERE / "scenarios.yaml").read_bytes()).hexdigest(),
        "tracker": tracker.name, "suite": args.suite, "config": tracker.config(),
    }


def run_synthetic(pool_map, tracker_args, *, fast: bool, sealed: bool) -> dict[str, Any]:
    """Scenarios, the development zoo and, if asked, the pooled sealed zoo."""
    from benchmarks.bars import ZOO_BARS, check, gate_g1
    from waper.evaluation.metrics import pool
    from waper.synthetic.scenarios import CATALOGUE

    labels = [f"{s}/{v}" for s, spec in CATALOGUE.items() for v in spec.variants
              if not fast or (spec.kind == "P" and (s != "S34" or v == "2.5deg_6h"))]
    seeds = FAST_SEEDS if fast else DEV_SEEDS
    dev = [f"zoo/{s}" for s in seeds]
    hidden = [f"zoo/{s}" for s in SEALED_SEEDS] if sealed else []
    # the longest scenes first, so that no worker starts one when the rest have finished
    order = sorted(labels, key=lambda x: "0.25deg" not in x)
    raw = dict(pool_map(_score, [(x, tracker_args) for x in [*order, *dev, *hidden]]))

    scenes = {}
    for label in labels:
        name, variant = label.split("/")
        twin = CATALOGUE[name].twins.get(variant)
        verdict = check(label, raw[label], raw.get(twin) if twin else None)
        scenes[label] = {"kind": CATALOGUE[name].kind, **_public(raw[label]), "bar": verdict}

    def pooled(names):
        ok = [raw[n] for n in names if "error" not in raw[n]]
        out = _public(pool(ok))
        out["scenes"], out["errors"] = len(names), len(names) - len(ok)
        out["bars"] = {k: out[k] is not None and (out[k] <= b if k == "track_far" else out[k] >= b)
                       for k, b in ZOO_BARS.items()}
        return out

    result: dict[str, Any] = {"scenes": scenes, "zoo_dev": pooled(dev),
                              "zoo_dev_by_seed": {n: _public(raw[n]) for n in dev}}
    if sealed:
        result["zoo_sealed"] = pooled(hidden)
    if not fast:
        result["gate_g1"] = gate_g1({k: raw[k] for k in labels})
    return result


def run_metamorphic(pool_map, tracker_args) -> dict[str, Any]:
    """M1-M8 on the synthetic scenes of ``METAMORPHIC_SCENES``."""
    from benchmarks.bars import METAMORPHIC_BAR
    from waper.evaluation.metamorphic import PROPERTIES

    tasks = [((s, p), tracker_args) for p in ("M2", "M3", *PROPERTIES[:1], *PROPERTIES[3:])
             for s in METAMORPHIC_SCENES]
    raw = dict(pool_map(_metamorphic, tasks))
    out: dict[str, Any] = {}
    for prop in PROPERTIES:
        rows = {s: raw[f"{prop} {s}"] for s in METAMORPHIC_SCENES}
        values = [v for r in rows.values() for v in r.values()]
        out[prop] = {"mean": round(sum(values) / len(values), 4), "worst": round(min(values), 4),
                     "passed": min(values) >= METAMORPHIC_BAR["synthetic"],
                     "scenes": {s: {k: round(v, 4) for k, v in r.items()} for s, r in rows.items()}}
    return {"properties": out}


def _cell(x: Any) -> str:
    if x is None:
        return "–"
    return f"{x:.2f}" if isinstance(x, float) else str(x)


def to_markdown(card: dict[str, Any]) -> str:
    """A table a person can read."""
    p = card["provenance"]
    lines = [f"# {p['tracker']} · {p['suite']} · {p['date']}", "", f"Commit `{p['commit'][:9]}`.", ""]
    if "rejudged" in p:
        lines += [p["rejudged"], ""]
    columns = ["n_truth", "n_tracks", "recall", "precision", "idf1", "fragmentation", "id_switches",
               "weld_rate", "span_rate", "event_f1", "c_g_rel_error", "centre_rmse_deg",
               "jump_fraction", "tracks_ge_48h"]
    if "scenes" in card:
        lines += [f"| scene | kind | bar | {' | '.join(columns)} |", "|---" * (len(columns) + 3) + "|"]
        for name, m in card["scenes"].items():
            bar = {True: "pass", False: "**miss**", None: ""}[m["bar"]["passed"]]
            cells = [_cell(m.get(c)) for c in columns] if "error" not in m else ["error"] * len(columns)
            lines.append(f"| {name} | {m['kind']} | {bar} | {' | '.join(cells)} |")
        zoo = ["scenes", "n_truth", "n_tracks", "idf1", "track_pod", "track_far", "recall",
               "precision", "fragmentation", "weld_rate", "span_rate", "jump_fraction"]
        lines += ["", f"| zoo | {' | '.join(zoo)} |", "|---" * (len(zoo) + 1) + "|"]
        lines += [f"| {k} | {' | '.join(_cell(card[k].get(c)) for c in zoo)} |"
                  for k in ("zoo_dev", "zoo_sealed") if k in card]
        if "gate_g1" in card:
            lines += ["", f"Gate G1: {'passed' if card['gate_g1']['passed'] else 'NOT passed'}."]
    if "properties" in card:
        lines += ["| property | mean | worst | bar |", "|---|---|---|---|"]
        lines += [f"| {k} | {r['mean']:.2f} | {r['worst']:.2f} | {'pass' if r['passed'] else '**miss**'} |"
                  for k, r in card["properties"].items()]
    if "windows" in card:
        keys = list(next(iter(card["windows"].values())))
        lines += [f"| window | {' | '.join(keys)} |", "|---" * (len(keys) + 1) + "|"]
        lines += [f"| {k} | {' | '.join(_cell(m[c]) for c in keys)} |"
                  for k, m in card["windows"].items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> Path:
    """Run a suite and write its scorecard; returns the path of the JSON file."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracker", default="legacy", choices=["legacy"])
    parser.add_argument("--suite", default="synthetic",
                        choices=["synthetic", "fast", "metamorphic", "real-dev"])
    parser.add_argument("--config", help="YAML configuration of the tracker")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    parser.add_argument("--out", type=Path, help="output path without a suffix")
    parser.add_argument("--sealed-zoo", action="store_true", help="also seeds 100-199, pooled")
    args = parser.parse_args(argv)
    if args.sealed_zoo and args.suite != "synthetic":
        parser.error("--sealed-zoo goes with --suite synthetic")

    tracker_args = (args.tracker, args.config)
    card: dict[str, Any] = {"provenance": _provenance(make_tracker(*tracker_args), args)}
    with ProcessPoolExecutor(args.jobs) as executor:
        if args.suite in ("synthetic", "fast"):
            card |= run_synthetic(executor.map, tracker_args, fast=args.suite == "fast",
                                  sealed=args.sealed_zoo)
        elif args.suite == "metamorphic":
            card |= run_metamorphic(executor.map, tracker_args)
        else:
            card["windows"] = {k: _public(m) for k, m in executor.map(
                _real, [(k, tracker_args) for k in REAL_DEV])}

    stem = args.out or HERE / "results" / f"{card['provenance']['date']}-{args.tracker}-{args.suite}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    path = stem.with_name(stem.name + ".json")
    path.write_text(json.dumps(card, indent=1) + "\n")
    stem.with_name(stem.name + ".md").write_text(to_markdown(card))
    print(to_markdown(card))
    return path


if __name__ == "__main__":
    main()
