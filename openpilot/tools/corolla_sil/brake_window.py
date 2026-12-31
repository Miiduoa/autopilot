"""Offline timing sweep of one fixed anonymous stop estimate in the Corolla SIL.

The same first recorded depth is supplied every 100 ms from the hypothetical
start. All starts before actual receipt are noncausal diagnostics. Detection
geometry is frozen. No annotations identify or position the delivered line.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_replay, crowd_score, edge_rear, edge_replay, edge_support
from openpilot.tools.corolla_sil import factor_replay, kitti_labels, kitti_motion, kitti_moving, moving_clearance
from openpilot.tools.corolla_sil import moving_projection, moving_replay, moving_trace, recheck_response
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.recovery_single import check_prefix

KEY, START, END, DELAY = 15, 30, 165, 5
RUNS = {"nominal": 74, "slow": 77}
COUNT = END - START + 1
# 10 Hz from the first in-range tick through recorded receipt.
ONSET = tuple(range(9, 40))


def constant(depth: float, start: int) -> Virtual:
  if type(start) is not int or not 0 <= start < COUNT or not np.isfinite(depth) or depth <= BUMPER + .3:
    raise ValueError("Invalid hypothetical first receipt or absolute depth")
  return Virtual(((),)*start + ((depth,),)*(COUNT-start), False, stopped_hold=12, recheck=True)


def recorded(directory, cache):
  seq = kitti_labels.load(directory)[KEY]
  motion = kitti_motion.load(directory, keys=[KEY])[KEY]
  cloud = moving_projection.points(seq.p2, kitti_moving.track(cache, KEY, "square"))
  forecasts = edge_support.predict(cloud, motion, seq.p2, START)
  depths = factor_replay.deliver(cloud[:, 0], forecasts.selected, forecasts.base.reference.z, START, END, DELAY)
  first = next(i for i, row in enumerate(depths) if row)
  if first != ONSET[-1] or len(depths[first]) != 1:
    raise ValueError("Expected one anonymous report at the recorded first delivery")
  return (moving_replay.window(KEY, START, END, seq.people, motion), Virtual(depths, False, stopped_hold=12, recheck=True),
          depths[first][0])


def rear(speed, end):
  """Use the last full SIL tick up to that pose's first pedestrian contact."""
  last = int(np.floor(end*100. + 1e-8))
  if not 0 <= last < len(speed):
    raise ValueError("Invalid observation interval")
  measures = {"rear_end_s": last/100.}
  for delay, name in ((1.5, "rear"), (1., "one"), (.5, "fast")):
    stats = edge_rear.score(speed[:last+1], delay, 2.5)
    measures.update({name+"_"+k: v for k, v in stats.items() if k != "closest_s"})
  return measures


def assess(gt, result, decisions, depth):
  """Compare contact, terminal stop short of the fixed line and rear hazards independently."""
  score = crowd_score.score(gt, result, -BUMPER)
  end = score["end_s"]
  c = result.cols
  keep = result.t <= end + 1e-10
  selected = [i for i, d in enumerate(decisions) if d.line is not None and i/20. <= end + 1e-10]
  front = c["x"] + BUMPER
  nearest = moving_clearance.closest(gt, front)
  if nearest is None or (nearest[0] == 0.) != score["contact"]:
    raise ValueError("Inconsistent contact geometry")
  limit = depth - .30
  crossed = np.flatnonzero(keep & (front >= limit))
  stop_short = bool(score["terminal_stop"] and front[-1] < limit)
  follower = rear(c["v_true"], end)
  return {"first_s": selected[0]/20. if selected else None,
          "last_s": selected[-1]/20. if selected else None,
          "passed_s": float(result.t[crossed[0]]) if len(crossed) else None,
          **recheck_response.deceleration(result, end),
          "min_pcm": float(c["pcm_cmd"][keep].min()), **score, "terminal_short": stop_short,
          "margin_m": float(limit-front[-1]) if score["terminal_stop"] else None,
          "nearest": nearest[2], "gap_m": float(nearest[0]), "nearest_s": float(nearest[1]),
          **follower, "joint": stop_short and follower["rear_contact_s"] is None}


def replay(scene, plan, plant):
  trial = crossing_replay.Trial(scene, plant, plan, plan, {}, {})
  return crossing_replay.execute(trial, plan)


def experiment(directory: Path, cache: Path, reports: Path):
  scene, actual, depth = recorded(directory, cache)
  saved = {int(r["run"]): r for r in bound_report.read(reports / "edge_replay.csv")}
  baseline = {}
  for plant, run in RUNS.items():
    info, result, log = replay(scene, actual, plant)
    moving_trace.verify({k: info[k] for k in edge_replay.FIELDS}, saved[run])
    if log[2*ONSET[-1]].line != depth-BUMPER-.30:
      raise ValueError("Unexpected first recorded line")
    baseline[plant] = result, log
  # Run key reference points first. The output is sorted by onset.
  priority = (9, 13, 17, 21, 28, 34, 39)
  order = priority + tuple(i for i in ONSET if i not in priority)
  for mode, tick in [("recorded", None), ("empty", None)] + [("fixed", t) for t in order]:
    for plant, run in RUNS.items():
      before, log = baseline[plant]
      if mode == "recorded":
        result, decisions = before, log
      else:
        plan = constant(depth, tick) if tick is not None else Virtual(((),)*COUNT, False, stopped_hold=12, recheck=True)
        info, result, decisions = replay(scene, plan, plant)
        check_prefix(result, before, (tick if tick is not None else ONSET[-1])/10.)
        if tick is not None:
          delta = depth-result.cols["x"][tick*10]
          if not 0. < delta <= 35. or info["wait_s"] != tick/10.:
            raise ValueError("A hypothetical receipt was not selected immediately")
          if tick == ONSET[0] and depth-result.cols["x"][tick*10-10] <= 35.:
            raise ValueError("Earlier in-range delivery available")
      index = tick if tick is not None else ONSET[-1] if mode == "recorded" else None
      common = {"run": run, "plant": plant, "mode": mode, "seq": KEY, "start": START, "end": END,
                "initial_kph": 3.6*scene.speed, "z_m": depth, "line_m": depth-BUMPER-.30,
                "receipt_s": None if index is None else index/10.,
                "range_m": None if index is None else float(depth - result.cols["x"][10*index])}
      for pose, gt in (("integrated", scene.gt), ("gps", scene.gps_gt)):
        row = {**common, "pose": pose, **assess(gt, result, decisions, depth)}
        if mode == "recorded" and pose == "integrated":
          moving_trace.verify({"rear_edge_"+k: row["rear_"+k] for k in ("contact_s", "min_gap_m", "closing_kph")}, saved[run])
        print(run, mode, tick, pose, row["contact_ids"], row["stop_s"], row["margin_m"], row["rear_contact_s"], flush=True)
        yield row


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == (args.reports / "edge_replay.csv").resolve():
    parser.error("Expected separate CSV output")
  rows = list(experiment(args.directory, args.cache, args.reports))
  if len(rows) != 4 * (len(ONSET)+2):
    raise ValueError("Incomplete paired sweep")
  rows.sort(key=lambda r: (r["run"], r["mode"], r["receipt_s"], r["pose"]))
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
