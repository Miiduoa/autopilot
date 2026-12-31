"""Repeat both sides of every pre-contact use of a previously distant observation.

Selection for this post-hoc audit is based on the diagnostic, not the outcome.
Measure time to deceleration separately from the first stop-line request.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, moving_recheck, moving_replay, moving_trace
from openpilot.tools.corolla_sil.crowd_score import _first_contact
from openpilot.tools.corolla_sil.moving_clearance import closest
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.sim import Result


def deceleration(result: Result, end: float) -> dict:
  c = result.cols
  on = (result.t <= end + 1e-10) & (c["enabled"] > 0.)
  return {
    "plan_s": moving_trace.first(on & (c["a_target"] <= -.5), 100),
    "pcm_s": moving_trace.first(on & (c["acc_sent"] > 0.) & (c["pcm_cmd"] <= -.5), 100),
    "decel_s": moving_trace.first(on & (c["a_true"] <= -.5), 100),
  }


OFFSETS = (-.25, -.10, 0., .10, .25)


def sensitivity(gt: np.ndarray, front: np.ndarray) -> str:
  """Shift the scored pedestrian tracks as a group. Never perturb the controller."""
  bits = []
  for right in OFFSETS:
    for forward in OFFSETS:
      time, _, _ = _first_contact(gt, front - forward, -right)
      bits.append("0" if time is None else "1")
  return "".join(bits)


def separation(gt: np.ndarray, result: Result, contact: bool) -> dict:
  front = result.cols["x"] + BUMPER
  near = closest(gt, front)
  mask = sensitivity(gt, front)
  if (near is not None and near[0] == 0.) != contact or (mask[len(mask) // 2] == "1") != contact:
    raise ValueError("Clearance inconsistent with recorded contact")
  gap, time, person = (None, None, None) if near is None else near
  return {"gap_m": gap, "nearest_s": time, "nearest_id": person, "contact_mask": mask,
          "nearest_kph": None if time is None else float(np.interp(time, result.t, result.cols["v_true"])) * 3.6}


def repeat(scene: moving_replay.Window, plan: Virtual, plant: str, saved: dict) -> dict:
  values, result, decisions = moving_replay.execute(scene, plan, plant)
  startup = camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
  extra = moving_recheck.audit(plan, result.cols["x"], decisions, values["end_s"]) if plan.recheck else {}
  moving_trace.verify({**values, **startup, **extra}, saved)
  gps = separation(scene.gps_gt, result, values["gps_contact"])
  return {
    "run": saved["run"], "source": saved["source"], "method": saved["method"], "plant": plant, "recheck": plan.recheck,
    "wait_s": values["wait_s"], **deceleration(result, values["end_s"]),
    **separation(scene.gt, result, values["contact"]), **{"gps_" + k: v for k, v in gps.items()},
  }


def tasks(directory: Path, cache: Path, reports: Path):
  def rows(name: str):
    with (reports / f"{name}.csv").open(newline="") as f:
      return list(csv.DictReader(f))

  previous, modified = rows("camera_pedestrian"), rows("moving_recheck")
  inputs = camera_pedestrian.cases(directory, cache, reports / "moving_selection.csv")
  for i, (task, old, new) in enumerate(zip(inputs, previous, modified, strict=True)):
    scene, plan, plant, names = task
    source, method, hold = names[0]
    for saved in (old, new):
      moving_trace.verify({"run": i, "source": source, "method": method, "hold": hold, "seq": scene.key,
                           "start": scene.start, "end": scene.end, "plant": plant}, saved)
    if int(new["recheck_ticks"]):
      yield scene, plan, plant, old
      yield scene, replace(plan, recheck=True), plant, new


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  files = ("moving_selection.csv", "camera_pedestrian.csv", "moving_recheck.csv")
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(args.reports / f).resolve() for f in files} or args.jobs < 1:
    parser.error("Expected a separate CSV output and positive worker count")
  work = list(tasks(args.directory, args.cache, args.reports))
  if not work:
    raise ValueError("No deferred selections to audit")
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = list(pool.map(repeat, *zip(*work, strict=True)))
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
