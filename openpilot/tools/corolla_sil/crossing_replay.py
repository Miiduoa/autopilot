"""Delayed forecast comparison in the isolated desktop longitudinal simulator.

Both alternatives replay the same recorded images. Only the list of incoming
depths changes. Reproduce prior metrics and keep adverse cases in the output.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, crossing_forecast, kitti_labels, kitti_motion, kitti_moving, kitti_regionlets
from openpilot.tools.corolla_sil import moving_eval, moving_recheck, moving_replay, moving_trace, recheck_response, recovery_recorded
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import Schedule, Selection, Virtual
from openpilot.tools.corolla_sil.moving_projection import points
from openpilot.tools.corolla_sil.recovery_single import check_prefix


@dataclass(frozen=True)
class Trial:
  scene: moving_replay.Window
  plant: str
  old: Virtual
  new: Virtual
  prior: dict
  saved: dict


def schedules(cloud: np.ndarray, motion, start: int, end: int, *, require_prior=False) -> tuple[Schedule, Schedule]:
  pred = crossing_forecast.forecast(cloud, motion, start)
  frames = cloud[:, 0].astype(int) - start + LAG

  def make(mask):
    lines: list[list[float]] = [[] for _ in range(end - start + 1)]
    for i in np.flatnonzero(mask & (frames >= LAG) & (frames < len(lines))):
      lines[frames[i]].append(float(pred.z[i]))
    return tuple(tuple(sorted(row)) for row in lines)

  if np.any(pred.original & ~pred.proposed):
    raise ValueError("Lost original report")
  return make(pred.original), make(crossing_forecast.confirmed(cloud, pred) if require_prior else pred.proposed)


def tasks(directory: Path, cache: Path, reports: Path, *, require_prior=False) -> list[Trial]:
  originals = [r for r in recovery_recorded.tasks(directory, cache, reports) if r[-1]["source"] != "labels"]
  windows = {(r[0].key, r[-1]["source"], r[0].start, r[0].end) for r in originals}
  data = kitti_labels.load(directory)
  motion = kitti_motion.load(directory, keys=sorted({k[0] for k in windows}))
  raw = kitti_regionlets.load(directory)
  histories = {}
  for key, source in sorted({k[:2] for k in windows}):
    seq = data[key]
    obs = moving_eval.reference(seq, raw[key]) if source == "regionlets" else kitti_moving.track(cache, key, source)
    cloud = points(seq.p2, obs)
    for k, name, start, end in sorted(windows):
      if (k, name) == (key, source):
        histories[k, name, start, end] = schedules(cloud, motion[k], start, end, require_prior=require_prior)

  with (reports / "recovery_recorded.csv").open(newline="") as f:
    saved = {r["run"]: r for r in csv.DictReader(f) if r["duration_s"] == "0"}
  work = []
  for scene, plan, plant, prior in originals:
    old, new = histories[scene.key, prior["source"], scene.start, scene.end]
    extra = int(prior["method"].split("_")[-1])
    if camera_pedestrian.shift(old, extra) != plan.depths:
      raise ValueError("Ordinary depths do not reproduce the original delayed reports")
    changed = replace(plan, depths=camera_pedestrian.shift(new, extra))
    work.append(Trial(scene, plant, plan, changed, prior, saved[prior["run"]]))
  if len(work) != 156 or len({w.prior["run"] for w in work}) != 156:
    raise ValueError("Incomplete detector and control comparisons")
  return work


def execute(trial: Trial, plan: Virtual):
  scene = trial.scene
  metrics, result, decisions = moving_replay.execute(scene, plan, trial.plant)
  c = result.cols
  startup = camera_pedestrian.startup(c["can_valid"], c["enabled"])
  audit = moving_recheck.audit(plan, c["x"], decisions, metrics["end_s"])
  gps = recheck_response.separation(scene.gps_gt, result, metrics["gps_contact"])
  info = {**metrics, **startup, **audit, **recheck_response.deceleration(result, metrics["end_s"]),
          **recheck_response.separation(scene.gt, result, metrics["contact"]), **{"gps_" + k: v for k, v in gps.items()}}
  return info, result, decisions


def shadow(plan: Virtual, result, decisions, end: float) -> dict:
  """Select ordinary reports on the proposed trajectory. Only the first difference shares the same prior history."""
  gate = Selection(plan)
  first = None
  counts = {"added": 0, "missing": 0, "closer": 0, "farther": 0}
  for i, new in enumerate(decisions):
    x = result.cols["x"][i * 5]
    old = next((v for v in gate.at(i, x) if v > x), None)
    if old == new.line:
      continue
    if first is None:
      first = i / 20.
    if i / 20. <= end + 1e-10:
      which = "added" if old is None else "missing" if new.line is None else "closer" if new.line < old else "farther"
      counts[which] += 1
  return {"first_difference_s": first, **{"shadow_" + k: v for k, v in counts.items()}}


def pair(trial: Trial) -> tuple[dict, dict]:
  change, result, decisions = execute(trial, trial.new)
  audit = shadow(trial.old, result, decisions, change["end_s"])
  first = audit["first_difference_s"]
  if trial.old != trial.new:
    # Even passed or unselected reports change alert and candidate counters.
    # Re-execute both arms whenever the input schedules differ at any tick.
    original, previous, _ = execute(trial, trial.old)
    check_prefix(result, previous, first)
  else:
    if first is not None:
      raise ValueError("Changed line with identical schedules")
    original, previous = change, result
  moving_trace.verify(original, trial.saved)
  if not trial.prior.items() <= trial.saved.items():
    raise ValueError("Baseline reports disagree")
  extra = [len(b) - len(a) for a, b in zip(trial.old.depths, trial.new.depths, strict=True)]
  if min(extra) < 0:
    raise ValueError("Suppressed original report")
  cutoff = min(change["end_s"], original["end_s"])
  use = result.t <= cutoff + 1e-10
  same = np.array_equal(result.cols["v_true"][use], previous.cols["v_true"][use])
  common = {k: trial.prior[k] for k in ("run", "source", "method", "hold")}
  common.update(extra_boxes=sum(extra), extra_frames=sum(v > 0 for v in extra), same_speed=same, **audit)
  return ({**common, "extended": False, **original}, {**common, "extended": True, **change})


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--require-prior", action="store_true", help="Require a previous proposal to admit any extra detection")
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
  args = parser.parse_args()
  inputs = ("moving_selection", "moving_recheck", "recovery_recorded")
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(args.reports / f"{f}.csv").resolve() for f in inputs}:
    parser.error("Expected separate CSV output")
  work = tasks(args.directory, args.cache, args.reports, require_prior=args.require_prior)
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = []
    for baseline, proposal in pool.map(pair, work):
      rows.extend((baseline, proposal))
      print(len(rows)//2, baseline["run"], baseline["extra_boxes"], proposal["first_difference_s"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
