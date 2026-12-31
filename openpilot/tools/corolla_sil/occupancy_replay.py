"""Offline temporal sensitivity of contact scoring on the same recorded pedestrian replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_replay, bound_report, crossing_replay, moving_trace
from openpilot.tools.corolla_sil import occupancy_time as timing
from openpilot.tools.corolla_sil.moving_gate import BUMPER
from openpilot.tools.corolla_sil.recovery_single import check_prefix

PAIRS = (("original", "extended"), ("original", "confirmed"), ("extended", "restore"))
IDENTITY = ("run", "source", "method", "plant", "seq", "start", "end")


def witness(gt, hit, miss, exposed):
  """Check a point inside the largest positive-length change, with each path scored independently."""
  if not exposed:
    return dict.fromkeys(("lag_ms", "time_s", "person", "type", "speed_kph"))
  a, b = max(exposed, key=lambda x: x[1]-x[0])
  lag = (a+b)/2.
  contact = timing.first_at(gt, hit.cols["x"]+BUMPER, lag)
  if contact is None or timing.first_at(gt, miss.cols["x"]+BUMPER, lag) is not None:
    raise ValueError("Could not reproduce the exposed interval")
  t, pid, kind = contact
  return {"lag_ms": lag*1000., "time_s": t, "person": pid, "type": kind,
          "speed_kph": 3.6*float(np.interp(t, hit.t, hit.cols["v_true"]))}


def describe(spans):
  return " ".join(f"[{a*1000:.6f},{b*1000:.6f}]" for a, b in spans)


def compare(info, gt, pose, arms):
  data = {}
  for name, (metrics, result, _) in arms.items():
    data[name] = timing.checked(gt, result.cols["x"] + BUMPER)
    hit = "gps_contact" if pose == "gps" else "contact"
    if (data[name][1][3] == "1") != metrics[hit]:
      raise ValueError("Mismatched nominal outcome")
  for base, candidate in PAIRS:
    (old, mask), (new, other) = data[base], data[candidate]
    row = {**info, "pose": pose, "before": base, "after": candidate, "prior_ms": describe(old), "final_ms": describe(new),
           "prior_mask": mask, "final_mask": other}
    for label, first, second in (("added", candidate, base), ("removed", base, candidate)):
      delta = timing.excess(data[first][0], data[second][0])
      row[label+"_ms"] = 1000.*sum(b-a for a, b in delta)
      sample = witness(gt, arms[first][1], arms[second][1], delta)
      row.update({label+"_"+k: v for k, v in sample.items()})
    yield row


def analyze(extended, confirmed, previous, reference, checked, restore):
  e, c = extended.trial, confirmed.trial
  info = {k: extended.saved[k] for k in IDENTITY}
  if (extended.mode != "extended" or confirmed.mode != "confirmed" or not info.items() <= confirmed.saved.items() or
      e.old != c.old or e.saved != c.saved or not np.array_equal(e.scene.gt, c.scene.gt) or not np.array_equal(e.scene.gps_gt, c.scene.gps_gt)):
    raise ValueError("Mismatched original replay")
  moving_trace.verify(previous[0], e.saved)
  for case, outcome in ((extended, reference), (confirmed, checked)):
    metrics, result, decisions = outcome
    diff = crossing_replay.shadow(case.trial.old, result, decisions, metrics["end_s"])
    moving_trace.verify({**metrics, **diff}, case.saved)
    check_prefix(result, previous[1], diff["first_difference_s"])
  restored = bound_replay.compare(e, reference, "restore")
  change = restored[4]
  moving_trace.verify({**info, "mode": "extended", "policy": "restore", "total_changes": len(change),
                       **{k: restored[0][k] for k in ("contact", "contact_s", "impact_kph", "gps_contact", "gps_contact_s", "gps_impact_kph")}},
                      restore)
  arms = {"original": previous, "extended": reference, "confirmed": checked, "restore": restored[:3]}
  return [r for pose, gt in (("integrated", e.scene.gt), ("gps", e.scene.gps_gt)) for r in compare(info, gt, pose, arms)]


def execute(args):
  extended, confirmed, restore = args
  reference = bound_replay.reference(extended)
  trial = extended.trial
  previous = reference if trial.old == trial.new else crossing_replay.execute(trial, trial.old)
  return analyze(extended, confirmed, previous, reference, bound_replay.reference(confirmed), restore)


def references(reports: Path):
  rows = bound_report.read(reports / "bound_replay.csv")
  bound_report.align(reports, rows)
  return {r["run"]: r for r in rows if r["mode"] == "extended" and r["policy"] == "restore"}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.csv.resolve().parent == args.reports.resolve() and args.csv.name != "occupancy_replay.csv"):
    parser.error("Expected separate CSV output")
  refs = references(args.reports)
  groups = [bound_replay.cases(args.directory, args.cache, args.reports, mode) for mode in ("extended", "confirmed")]
  work = [(e, c, refs.pop(e.saved["run"])) for e, c in zip(*groups, strict=True)]
  if refs or len(work) != 156:
    raise ValueError("Incomplete runs")
  rows = []
  with ProcessPoolExecutor(args.jobs) as pool:
    for group in pool.map(execute, work):
      rows.extend(group)
      print(len(rows)//6, group[0]["run"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
