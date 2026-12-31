"""Desktop-only candidate study on the same delayed approach and deceleration windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

from openpilot.tools.corolla_sil import bound_replay, crossing_replay, factor_plane, factor_replay, kitti_labels, kitti_motion
from openpilot.tools.corolla_sil import kitti_moving, kitti_regionlets, moving_eval, moving_projection, moving_recheck, moving_trace
from openpilot.tools.corolla_sil import occupancy_replay, occupancy_time
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Selection
from openpilot.tools.corolla_sil.recovery_single import check_prefix


def schedules(directory, cache, windows, *, predict=factor_plane.predict):
  """Build each perception history once, without using the vehicle dynamics or outcomes."""
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=sorted({k[0] for k in windows}))
  regionlets = kitti_regionlets.load(directory)
  results = {}
  for key, source in sorted({k[:2] for k in windows}):
    scene = labels[key]
    if source not in ("regionlets", "square", "faster"):
      raise ValueError("Unexpected detector")
    obs = moving_eval.reference(scene, regionlets[key]) if source == "regionlets" else kitti_moving.track(cache, key, source)
    cloud = moving_projection.points(scene.p2, obs)
    for k, src, start, end in sorted(windows):
      if (k, src) == (key, source):
        check = predict(cloud, motions[key], scene.p2, start)
        pred = check.reference
        for delay in factor_replay.DELAYS:
          plans = tuple(factor_replay.deliver(cloud[:, 0], mask, pred.z, start, end, delay)
                        for mask in (pred.original, check.selected, pred.proposed))
          results[k, src, start, end, delay] = plans
  return results


def identify(case):
  scene = case.trial.scene
  extra = int(case.saved["method"].split("_")[-1])
  return scene.key, case.saved["source"], scene.start, scene.end, factor_replay.LAG + extra


def count(plans):
  """Retain duplicate reports. Each schedule must be a sub-multiset of its successor at every frame."""
  totals = [0, 0, 0]
  for triple in zip(*plans, strict=True):
    for previous, current in pairwise(triple):
      remaining = list(current)
      for value in previous:
        remaining.remove(value)
    for i, row in enumerate(triple):
      totals[i] += len(row)
  a, b, c = totals
  return {"original_boxes": a, "extended_extra": c-a, "kept_extra": b-a}


def divergence(plan, result, decisions):
  """Audit both candidates and selected lines before considering a duplicate path."""
  selector = Selection(plan)
  shadow, changed = [], []
  for i, d in enumerate(decisions):
    x = result.cols["x"][5*i]
    row = selector.at(i, x)
    line = next((v for v in row if v > x), None)
    shadow.append(replace(d, candidates=row, line=line))
    if d.line != line:
      changed.append(i)
  moving_recheck.audit(plan, result.cols["x"], shadow, result.t[-1])
  return changed[0]/20. if changed else None


def timing(gt, before, after):
  a, mask = occupancy_time.checked(gt, before.cols["x"] + BUMPER)
  b, other = occupancy_time.checked(gt, after.cols["x"] + BUMPER) if after is not before else (a, mask)
  exposed, lost = occupancy_time.excess(b, a), occupancy_time.excess(a, b)
  witness = occupancy_replay.witness(gt, after, before, exposed)
  return {"prior_mask": mask, "mask": other, "ranges_ms": occupancy_replay.describe(b),
          "removed_ms": 1000.*sum(q-p for p, q in lost), "added_ms": 1000.*sum(q-p for p, q in exposed),
          **{"added_"+k: v for k, v in witness.items()}}


def evaluate(case, plans, reference):
  baseline, prior, log = reference
  trial = case.trial
  old, filtered, expanded = plans
  if trial.old.depths != old or trial.new.depths != expanded or case.mode != "extended":
    raise ValueError("Reference inputs do not match")
  shadow = crossing_replay.shadow(trial.old, prior, log, baseline["end_s"])
  moving_trace.verify({**baseline, **shadow}, case.saved)
  plan = replace(trial.new, depths=filtered)
  first = divergence(plan, prior, log)
  if first is None:
    # Only path-dependent metrics are taken from the reference. Candidate
    # sets and their lifetimes may still differ from the extended predictor.
    metrics, result = baseline, prior
  else:
    metrics, result, decisions = crossing_replay.execute(trial, plan)
    check_prefix(result, prior, first)
    if divergence(trial.new, result, decisions) != first:
      raise ValueError("Inconsistent divergence")
  end = min(metrics["end_s"], baseline["end_s"])
  keep = result.t <= end + 1e-10
  dv = 3.6*(result.cols["v_true"][keep] - prior.cols["v_true"][keep])
  fields = ("wait_s", "decel_s", "peak_decel", "stop_s", "terminal_stop", "restarts", "occupied_restarts",
            "contact", "contact_id", "contact_type", "contact_s", "impact_kph", "gap_m", "contact_mask",
            "gps_contact", "gps_contact_s", "gps_impact_kph", "gps_gap_m", "gps_nearest_id", "gps_contact_mask")
  row = {k: case.saved[k] for k in occupancy_replay.IDENTITY}
  row.update(**count(plans), first_s=first, common_end_s=end, slower_kph=float(-dv.min()), faster_kph=float(dv.max()))
  row.update({k: metrics[k] for k in fields})
  for prefix, gt in (("", trial.scene.gt), ("gps_", trial.scene.gps_gt)):
    data = timing(gt, prior, result)
    row.update({prefix+k: v for k, v in data.items()})
  return row


def execute(args):
  case, plans = args
  return evaluate(case, plans, bound_replay.reference(case))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.csv.resolve().parent == args.reports.resolve() and args.csv.name != "plane_replay.csv"):
    parser.error("Expected separate CSV output")
  cases = list(bound_replay.cases(args.directory, args.cache, args.reports, "extended"))
  plans = schedules(args.directory, args.cache, {identify(c)[:4] for c in cases})
  work = [(c, plans[identify(c)]) for c in cases]
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = []
    for r in pool.map(execute, work):
      rows.append(r)
      print(len(rows), r["run"], r["first_s"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
