"""Desktop run 111 with perturbed monocular height and speed. The full window changes, not just frame 34."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_forecast, crossing_replay, crowd_score, kitti_labels, kitti_motion
from openpilot.tools.corolla_sil import kitti_moving, moving_projection, moving_replay, moving_trace, occupancy_forecast, occupancy_replay
from openpilot.tools.corolla_sil import occupancy_time
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual

START, END = 30, 165
ARMS = ("original", "extended", "confirmed")


def schedule(frames, mask, depths):
  if (frames.shape != mask.shape or frames.shape != depths.shape or mask.dtype != bool or
      not np.isfinite(depths).all() or np.any(frames != np.floor(frames))):
    raise ValueError("Expected aligned finite estimates and a boolean mask")
  lines: list[list[float]] = [[] for _ in range(END-START+1)]
  for i in np.flatnonzero(mask & (frames >= START) & (frames + LAG <= END)):
    lines[int(frames[i]) + LAG - START].append(float(depths[i]))
  return tuple(tuple(sorted(row)) for row in lines)


def tasks(directory, cache, reports):
  seq = kitti_labels.load(directory)[15]
  motion = kitti_motion.load(directory, keys=[15])[15]
  scene = moving_replay.window(15, START, END, seq.people, motion)
  cloud = moving_projection.points(seq.p2, kitti_moving.track(cache, 15, "faster"))
  frames = cloud[:, 0]
  i, = np.flatnonzero((frames == 34) & (cloud[:, 1] == 2))
  base, expanded = crossing_replay.schedules(cloud, motion, START, END)
  _, checked = crossing_replay.schedules(cloud, motion, START, END, require_prior=True)
  nominal = (base, expanded, checked)
  prior, extended = [r for r in bound_report.read(reports / "crossing_replay.csv") if r["run"] == "111"]
  _, confirmed = [r for r in bound_report.read(reports / "crossing_checked.csv") if r["run"] == "111"]
  probe = {(float(r["height_m"]), float(r["speed_scale"])): r for r in bound_report.read(reports / "occupancy_forecast.csv")}
  for params, capture, pred in occupancy_forecast.variants(cloud, seq.p2, motion, START):
    masks = pred.original, pred.proposed, crossing_forecast.confirmed(capture, pred)
    report = probe.pop(params)
    moving_trace.verify({"probe111_z_m": float(pred.z[i]), "probe111_original": bool(masks[0][i]),
                         "probe111_proposed": bool(masks[1][i]), "probe111_confirmed": bool(masks[2][i])}, report)
    for arm, mask, expected, reference in zip(ARMS, masks, nominal, (prior, extended, confirmed), strict=True):
      lines = schedule(frames, mask, pred.z)
      if params == occupancy_forecast.NOMINAL and lines != expected:
        raise ValueError("Different nominal inputs")
      yield scene, params, arm, lines, bool(mask[i]), float(pred.z[i]), reference
  if probe:
    raise ValueError("Unexpected forecast perturbation")


def run(args):
  scene, params, arm, lines, enabled, depth, reference = args
  plan = Virtual(lines, False, stopped_hold=12, recheck=True)
  trial = crossing_replay.Trial(scene, "slow", plan, plan, {}, {})
  metrics, result, decisions = crossing_replay.execute(trial, plan)
  if params == occupancy_forecast.NOMINAL:
    moving_trace.verify(metrics, reference)
  tick = 2*(34 + LAG - START)
  decision = decisions[tick]
  limit = depth - BUMPER - .30
  distance = depth - result.cols["x"][5*tick]
  selected = enabled and decision.line == limit
  if selected and not BUMPER + .30 < distance <= 35.:
    raise ValueError("Invalid range for an immediate selection")
  fields = ("contact_id", "contact_type", "contact_s", "impact_kph")
  gps = crowd_score.score(scene.gps_gt, result, -BUMPER)
  info = {"run": 111, "height_m": params[0], "speed_scale": params[1], "arm": arm,
          "proposed34": enabled, "range34_m": float(distance), "selected34": selected,
          **{k: metrics[k] for k in ("wait_s", "decel_s", "peak_decel", "stop_s", *fields)},
          **{"gps_"+k: gps[k] for k in fields}}
  for key, gt in (("", scene.gt), ("gps_", scene.gps_gt)):
    spans, mask = occupancy_time.checked(gt, result.cols["x"] + BUMPER)
    info[key+"range_ms"] = occupancy_replay.describe(spans)
    info[key+"mask"] = mask
  return info


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.csv.resolve().parent == args.reports.resolve() and args.csv.name != "occupancy_probe.csv"):
    parser.error("Expected separate CSV output")
  work = list(tasks(args.directory, args.cache, args.reports))
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = list(pool.map(run, work))
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
