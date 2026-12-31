"""Offline closed-loop comparison of current-box uncertainty to the prior 20 m replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_replay, bound_report, crossing_replay, edge_support, moving_trace
from openpilot.tools.corolla_sil import occupancy_replay, plane_replay, rebound_follow
from openpilot.tools.corolla_sil.recovery_single import check_prefix

FIELDS = ("wait_s", "decel_s", "peak_decel", "stop_s", "terminal_stop", "restarts", "occupied_restarts",
          "contact", "contact_id", "contact_type", "contact_s", "impact_kph", "gap_m", "contact_mask",
          "gps_contact", "gps_contact_s", "gps_impact_kph", "gps_gap_m", "gps_nearest_id", "gps_contact_mask")


def masks(points, motion, p2, start):
  """Use the schedule builder for the nested triple (1.7 s, 20 m, edge)."""
  data = edge_support.predict(points, motion, p2, start)
  pred = replace(data.base.reference, proposed=data.selected)
  return replace(data.base, reference=pred)


def schedules(directory, cache, windows):
  return plane_replay.schedules(directory, cache, windows, predict=masks)


def prior(table):
  rows = [r for r in bound_report.read(table) if int(r["limit_m"]) == edge_support.LIMIT]
  if len(rows) != 156 or len({r["run"] for r in rows}) != 156:
    raise ValueError("Incomplete 20 m baseline")
  return {r["run"]: r for r in rows}


def compare(trial, plan, old, trace):
  """A changed target requires its own trajectory even if it first differs after a contact."""
  _, before, log = trace
  first = plane_replay.divergence(plan, before, log)
  if first is None:
    return first, trace
  fresh = crossing_replay.execute(trial, plan)
  _, after, new_log = fresh
  check_prefix(after, before, first)
  if plane_replay.divergence(old, after, new_log) != first:
    raise ValueError("Inconsistent first divergence")
  return first, fresh


def outcomes(scene, before, after):
  """Speed differences use a common pre-contact horizon. Contact sensitivity uses each full trace."""
  baseline, old, _ = before
  current, result, _ = after
  end = min(current["end_s"], baseline["end_s"])
  if not np.array_equal(result.t, old.t):
    raise ValueError("Mismatched replay clocks")
  keep = result.t <= end + 1e-10
  dv = 3.6*(result.cols["v_true"][keep] - old.cols["v_true"][keep])
  row = {"common_end_s": end, "slower_kph": float(-dv.min()), "faster_kph": float(dv.max())}
  row.update({k: current[k] for k in FIELDS})
  for prefix, gt in (("", scene.gt), ("gps_", scene.gps_gt)):
    data = plane_replay.timing(gt, old, result)
    row.update({prefix+k: v for k, v in data.items()})
  return row


def rear(before, after, end):
  """Independent hypothetical rear vehicle. Stop scoring at or before either pedestrian contact."""
  row = {}
  for name, trace in (("base", before), ("edge", after)):
    result = trace[1]
    speed = result.cols["v_true"][result.t <= end+1e-10]
    delayed = rebound_follow.follow(speed, 1.5, 2.5)
    data = rebound_follow.measure(speed, delayed, 10.)
    for key in ("contact_s", "min_gap_m", "closing_kph"):
      row[f"rear_{name}_{key}"] = data[key]
  return row


def evaluate(case, plans, reference, earlier):
  trial = case.trial
  old, base, extra = plans
  if old != trial.old.depths or case.mode != "extended":
    raise ValueError("Changed original detections")
  identity = {k: case.saved[k] for k in occupancy_replay.IDENTITY}
  counts = plane_replay.count(plans)
  history, result, log = reference
  shadow = crossing_replay.shadow(trial.old, result, log, history["end_s"])
  moving_trace.verify({**history, **shadow}, case.saved)
  base_plan = replace(trial.new, depths=base)
  new_plan = replace(trial.new, depths=extra)
  original_delta, prior_trace = compare(trial, base_plan, trial.new, reference)
  verify = {**identity, "original_boxes": counts["original_boxes"], "kept_extra": counts["kept_extra"], "first_s": original_delta,
            **{k: prior_trace[0][k] for k in FIELDS}}
  moving_trace.verify(verify, earlier)
  first, current = compare(trial, new_plan, base_plan, prior_trace)
  scores = outcomes(trial.scene, prior_trace, current)
  row = {**identity, "prior_boxes": counts["original_boxes"]+counts["kept_extra"],
         "added_boxes": counts["extended_extra"]-counts["kept_extra"], "base_delta_s": original_delta, "first_s": first,
         **scores, **rear(prior_trace, current, scores["common_end_s"])}
  return row, prior_trace, current


def run(args):
  case, plans, earlier = args
  return evaluate(case, plans, bound_replay.reference(case), earlier)[0]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.csv.resolve().parent == args.reports.resolve() and args.csv.name != "edge_replay.csv"):
    parser.error("Expected separate CSV output")
  cases = list(bound_replay.cases(args.directory, args.cache, args.reports, "extended"))
  saved = prior(args.reports / "near_replay.csv")
  plans = schedules(args.directory, args.cache, {plane_replay.identify(c)[:4] for c in cases})
  work = [(c, plans[plane_replay.identify(c)], saved[c.saved["run"]]) for c in cases]
  rows = []
  with ProcessPoolExecutor(args.jobs) as pool:
    for row in pool.map(run, work):
      rows.append(row)
      print(len(rows), row["run"], row["added_boxes"], row["first_s"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
