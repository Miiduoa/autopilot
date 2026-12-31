"""Desktop longitudinal replays of delayed reports crossing the 35 m boundary.

Audit every selected bound on the resulting path independently of the
selector's queues. No person IDs or contact labels enter the decision.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, moving_replay
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual


def audit(plan: Virtual, travel: np.ndarray, decisions: list[moving_replay.Decision], end_s: float) -> dict:
  """Reconstruct the most recent ordinary and deferred observations on the same path."""
  n = len(plan)
  if (not plan.recheck or len(decisions) != 2*n - 1 or travel.shape != (10*(n-1) + 1,) or
      not np.isfinite(travel).all() or not 0 <= end_s <= (n-1) / 10. + 1e-9):
    raise ValueError("Invalid recheck trajectory")
  ordinary: tuple[float, ...] = ()
  selected: tuple[float, ...] = ()
  last = -1
  origin = -1
  first: dict = {"recheck_s": None, "receipt_s": None, "receipt_m": None, "recheck_m": None, "first_bound_m": None}
  counts = [0, 0, 0]
  checked = 0
  for tick, decision in enumerate(decisions):
    frame = tick // 2
    x = float(travel[5 * tick])
    if tick % 2 == 0:
      # The ordinary policy keeps only its last accepted row. A deferred
      # result may never become this row or change the time it expires.
      now = {z - BUMPER - .30 for z in plan.depths[frame] if 0. < z - x <= 35.}
      if now:
        ordinary, last = tuple(sorted(now)), frame
      elif ordinary:
        stopped = x == travel[10*(frame-1)] and max(ordinary) > x
        ttl = plan.stopped_hold if stopped and plan.stopped_hold is not None else plan.hold
        if frame - last > ttl:
          ordinary = ()
      selected, origin = ordinary, -1
      if not ordinary:
        # Enumerate every eligible receipt time from oldest to newest.
        for r in range(max(0, frame - plan.hold), frame):
          eligible = {z - BUMPER - .30 for z in plan.depths[r] if z - travel[10*r] > 35. and 0. < z - x <= 35.}
          if eligible:
            selected, origin = tuple(sorted(eligible)), r

    expected = next((line for line in selected if line > x), None)
    if decision.candidates != selected or decision.line != expected:
      raise ValueError(f"Unexplained recheck selection at tick {tick}")
    if tick / 20. > end_s + 1e-10:
      continue
    checked += 1
    if origin < 0 or expected is None:
      continue
    counts[frame - origin - 1] += 1
    if first["recheck_s"] is None:
      depth = expected + BUMPER + .30
      first.update(recheck_s=tick/20., receipt_s=origin/10., receipt_m=depth - float(travel[10*origin]),
                   recheck_m=depth - x, first_bound_m=expected)
  return {**first, "checked_ticks": checked, "recheck_ticks": sum(counts),
          "age1_ticks": counts[0], "age2_ticks": counts[1], "age3_ticks": counts[2]}


def evaluate(scene: moving_replay.Window, plan: Virtual, plant: str) -> dict:
  metrics, result, decisions = moving_replay.execute(scene, plan, plant)
  startup = camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
  details = audit(plan, result.cols["x"], decisions, metrics["end_s"])
  return {**metrics, **startup, **details}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--selection", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=3)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == args.selection.resolve() or args.jobs < 1:
    parser.error("Expected a separate CSV output and positive worker count")
  tasks = [(scene, replace(plan, recheck=True), plant, names)
           for scene, plan, plant, names in camera_pedestrian.cases(args.directory, args.cache, args.selection)]
  moving_replay.run(tasks, args.jobs, args.csv, evaluator=evaluate)


if __name__ == "__main__":
  main()
