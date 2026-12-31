"""Rebuild the selected paired drives and project continuous rear-driver motion from t=0."""
import argparse
from collections import Counter
import math
from pathlib import Path

from openpilot.tools.corolla_sil import inward_tail as study, inward_tail_driver as rear, moving_trace

METHODS = study.driver.DRIVERS
DETAIL = ("lag_s", "cap", "initial_m", "pre_min_m", "pre_time_s", "pre_kph", "change_m", "event", "paired_end_s",
          "spread_min_m", "guard_min_m", "loss_m", "spread_end_m", "guard_end_m", "spread_hit_s", "spread_kph",
          "guard_hit_s", "guard_kph", "longer", "full_min_m", "full_time_s", "full_kph")


def project(trials):
  cache = {}
  for trial in trials:
    case, ids, leads, change, ends = trial
    key = (case.pair, ids, change, ends)
    if key not in cache:
      cache[key] = list(rear.rows(leads, change, ends))
    print(case, change, min(ends), flush=True)
    yield trial, cache[key]


def summarize(identity, rows):
  """The event columns use the same front deadline. All gap deltas stop at the first contact on either side."""
  counts = Counter(r["event"] for r in rows)
  valid = [r for r in rows if r["event"] != "early"]
  before = [r for r in rows if r["event"] == "early"]
  longer = [r for r in valid if r.get("longer")]
  clear = [r for r in valid if r["event"] == "clear"]
  if not clear or counts.total() != 128:
    raise ValueError("Incomplete rear comparison")
  trip = [min(r["pre_min_m"], r["spread_min_m"])-min(r["pre_min_m"], r["guard_min_m"]) for r in valid]
  line = {**identity, "trip_closer_cm": sum(d >= .01 for d in trip), "trip_loss_m": max(0., *trip),
          "early": counts["early"], "eligible": len(valid), "clear": counts["clear"],
          "spread_only": counts["spread"], "guard_only": counts["guard"], "both": counts["both"],
          "guard_closer_cm": sum(r["loss_m"] >= .01 for r in valid), "spread_closer_cm": sum(r["loss_m"] <= -.01 for r in valid),
          "spread_below_half": sum(r["spread_min_m"] < .50 for r in valid), "guard_below_half": sum(r["guard_min_m"] < .50 for r in valid),
          "min_spread_m": min(r["spread_min_m"] for r in valid), "min_guard_m": min(r["guard_min_m"] for r in valid),
          "worst_loss_m": max(0., *(r["loss_m"] for r in valid)), "best_gain_m": max(0., -min(r["loss_m"] for r in valid)),
          "end_loss_m": max(r["spread_end_m"]-r["guard_end_m"] for r in valid),
          "end_guard_lower": sum(r["spread_end_m"]-r["guard_end_m"] >= .01 for r in valid),
          "last_early_s": max((r["pre_time_s"] for r in before), default=None),
          "longer_n": len(longer), "late_hits": sum(r["full_kph"] is not None for r in longer),
          "longer_min_m": min((r["full_min_m"] for r in longer), default=None)}
  # Retain every post-divergence first hit, as well as matched examples without hits.
  examples = []
  near = min(clear, key=lambda r: r["guard_min_m"])
  worst = max(clear, key=lambda r: r["loss_m"])
  best = min(clear, key=lambda r: r["loss_m"])
  if worst["loss_m"] <= 1e-6:
    worst = None
  if best["loss_m"] >= -1e-6:
    best = None
  full = valid[trip.index(max(trip))] if max(trip) > 1e-6 else None
  final = max(valid, key=lambda r: r["spread_end_m"]-r["guard_end_m"])
  late = min(longer, key=lambda r: r["full_min_m"], default=None)
  early = max(before, key=lambda r: r["pre_kph"], default=None)
  for r in rows:
    flags = [tag for tag, chosen in (("near", near), ("loss", worst), ("gain", best), ("end", final),
                                     ("trip", full), ("long", late), ("early", early)) if r is chosen]
    if r["event"] not in ("early", "clear"):
      flags.append("hit")
    if (r["lag_s"], r["cap"], r["initial_m"]) == (1.5, 2.5, 12.):
      flags.append("sample")
    if flags:
      examples.append({"case": identity["case"], "driver": identity["driver"], "reason": "+".join(flags),
                       **{k: r.get(k) for k in DETAIL}})
  return line, examples


def score(groups, projected):
  rows, details, extended = [], [], []
  seen, paths = {}, {}
  for i, (c, data) in enumerate(zip(groups, projected, strict=True), 1):
    (actual, ids, leads, change, ends), comparisons = data
    if actual != c or len(comparisons) != 256 or set(study.driver.grid()) != {
        (r["driver"], r["lag_s"], r["cap"], r["initial_m"]) for r in comparisons}:
      raise ValueError("Mismatched trial or grid")
    planned = seen.setdefault((c.pair, ids, change, ends), i)
    if (planned != i) != (c.scene == "jump"):
      raise ValueError("Unexpected sharing of ordered inputs")
    # Identical velocity histories can occur even for different stop lines. Exclude post-contact samples.
    aliases = {}
    for arm, end, speed in zip(study.ARMS, ends, leads, strict=True):
      n = math.ceil(end/rear.DT-1e-10)+1
      aliases[arm+"_path"] = paths.setdefault((arm, end, speed[:n].tobytes()), i)
    for r in comparisons:
      if r.get("full_kph") is None:
        continue
      arm = r["longer"]
      j = study.ARMS.index(arm)
      tick = r["full_time_s"]/rear.DT
      k = int(tick)
      v = leads[j]
      ego = float(v[k]+(tick-k)*(v[min(k+1, len(v)-1)]-v[k]))*3.6
      extended.append({"case": i, "arm": arm, "path": aliases[arm+"_path"],
                       **{key: r[key] for key in ("driver", "lag_s", "cap", "initial_m")},
                       "from_s": min(ends), "from_m": r[arm+"_end_m"], "hit_s": r["full_time_s"],
                       "ego_kph": ego, "closing_kph": r["full_kph"]})
    for method in METHODS:
      identity = {"case": i, "plant": c.plant, "delay": c.delay, "scene": c.scene, "front": groups[c], "driver": method, **aliases,
                  "same_as": planned if planned != i else None, "change_s": change, "spread_until_s": ends[0], "guard_until_s": ends[1]}
      line, examples = summarize(identity, [r for r in comparisons if r["driver"] == method])
      rows.append(line)
      if planned == i:
        details.extend(examples)
  return rows, details, extended


def write(out, tables):
  out.mkdir(exist_ok=True, parents=True)
  for name, rows in zip(("inward_tail", "inward_tail_examples", "inward_tail_late"), tables, strict=True):
    moving_trace.write(out/(name+".csv"), rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.reports.resolve() == args.out.resolve():
    parser.error("Choose a separate output directory")
  groups, prior = study.references(args.reports)
  trials = study.trials(groups, prior, study.rebuild(groups))
  write(args.out, score(groups, project(trials)))


if __name__ == "__main__":
  main()
