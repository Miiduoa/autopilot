"""Offline factorial replay of delayed, monocular estimates in two previously adverse windows.

The sensor-clock delay (before control) is separate from the optional shift of
the true person trajectories (scoring only). Depth and lateral masks can be
varied independently for diagnosis. No labels enter the prediction stream.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, camera_pedestrian, crossing_forecast, crossing_replay, crowd_score
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_moving, moving_projection, moving_replay, moving_trace
from openpilot.tools.corolla_sil import occupancy_forecast as perturb
from openpilot.tools.corolla_sil import occupancy_replay, occupancy_time
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.occupancy_probe import ARMS

RUNS = (104, 111)
DELAYS = (2, 3, 5)
NOMINAL = (1.70, 1.70, 1.)
# Use the previous example, not a new search for maximal speed.
SHIFT = .26111089


def settings():
  yield NOMINAL
  for h in perturb.HEIGHTS:
    for scale in perturb.SCALES:
      if (h, h, scale) != NOMINAL:
        yield h, h, scale
    if h != NOMINAL[0]:
      yield h, NOMINAL[1], 1.
      yield NOMINAL[0], h, 1.


def deliver(frames, mask, depth, start, end, delay):
  if (delay not in DELAYS or start >= end or start < 0 or frames.ndim != 1 or frames.shape != mask.shape or
      mask.dtype != bool or depth.shape != mask.shape or not np.isfinite(depth).all() or not np.isfinite(frames).all() or
      np.any(frames != np.floor(frames)) or np.any(frames < 0)):
    raise ValueError("Expected aligned observations and a valid in-window delivery schedule")
  rows: list[list[float]] = [[] for _ in range(end-start+1)]
  for i in np.flatnonzero(mask & (frames >= start) & (frames+delay <= end)):
    rows[int(frames[i])-start+delay].append(float(depth[i]))
  return tuple(tuple(sorted(row)) for row in rows)


@dataclass(frozen=True)
class Case:
  run: int
  arm: str
  delay: int
  lateral: float
  depth: float
  scale: float
  scene: moving_replay.Window
  plant: str
  plan: Virtual
  original: dict | None
  probe: dict | None


def history(reports, run):
  extended, checked = (bound_report.read(reports / f"{n}.csv") for n in ("crossing_replay", "crossing_checked"))
  ref, = [r for r in extended if r["run"] == str(run) and r["extended"] == "False"]
  same = ("source", "seq", "start", "end", "plant")
  rows = {}
  for arm, table in zip(ARMS, (extended, extended, checked), strict=True):
    for r in table:
      if any(r[k] != ref[k] for k in same) or r["extended"] != str(arm != "original"):
        continue
      key = arm, int(r["method"].split("_")[-1]) + LAG
      if key in rows or key[1] not in DELAYS:
        raise ValueError("Invalid delay reference")
      rows[key] = r
  if len(rows) != 9:
    raise ValueError("Missing reference")
  return ref, rows


def cases(directory, cache, reports):
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=[15, 19])
  probes = {(r["arm"], float(r["height_m"]), float(r["speed_scale"])): r
            for r in bound_report.read(reports / "occupancy_probe.csv")}
  for run in RUNS:
    ref, saved = history(reports, run)
    key, start, end = (int(ref[k]) for k in ("seq", "start", "end"))
    seq, motion = labels[key], motions[key]
    scene = moving_replay.window(key, start, end, seq.people, motion)
    cloud = moving_projection.points(seq.p2, kitti_moving.track(cache, key, ref["source"]))
    base, expanded = crossing_replay.schedules(cloud, motion, start, end)
    _, checked = crossing_replay.schedules(cloud, motion, start, end, require_prior=True)
    estimates = {params: pred for params, _, pred in perturb.variants(cloud, seq.p2, motion, start)}
    for h, z, scale in settings():
      pred = estimates[h, scale]
      depth = estimates[z, 1.].z
      masks = (pred.original, pred.proposed, crossing_forecast.confirmed(cloud, pred))
      for arm, mask, standard in zip(ARMS, masks, (base, expanded, checked), strict=True):
        for delay in DELAYS:
          rows = deliver(cloud[:, 0], mask, depth, start, end, delay)
          original, probe = None, None
          if (h, z, scale) == NOMINAL:
            if rows != camera_pedestrian.shift(standard, delay-LAG):
              raise ValueError("Could not reproduce a nominal warning history")
            original = saved[arm, delay]
          if run == 111 and delay == 2 and h == z:
            probe = probes.pop((arm, h, scale))
          plan = Virtual(rows, False, stopped_hold=12, recheck=True)
          yield Case(run, arm, delay, h, z, scale, scene, ref["plant"], plan, original, probe)
  if probes:
    raise ValueError("Unused probe rows")


def timing(gt, result):
  bumper = result.cols["x"] + BUMPER
  spans, mask = occupancy_time.checked(gt, bumper)
  point = occupancy_time.first_at(gt, bumper, SHIFT)
  if (point is not None) != occupancy_time.includes(spans, SHIFT):
    raise ValueError("Changed outcome at the earlier example")
  return {"range_ms": occupancy_replay.describe(spans), "mask": mask, "shift_id": point[1] if point else None,
          "shift_type": point[2] if point else None, "shift_s": point[0] if point else None,
          "shift_kph": 3.6*float(np.interp(point[0], result.t, result.cols["v_true"])) if point else None}


def execute(case):
  trial = crossing_replay.Trial(case.scene, case.plant, case.plan, case.plan, {}, {})
  info, result, decisions = crossing_replay.execute(trial, case.plan)
  if case.original is not None:
    moving_trace.verify(info, case.original)
  scene = case.scene
  gps = crowd_score.score(scene.gps_gt, result, -BUMPER)
  fields = ("contact_id", "contact_type", "contact_s", "impact_kph")
  initial = next((d.line for d in decisions if d.line is not None), None)
  row = {"run": case.run, "arm": case.arm, "delay_s": case.delay/10., "lateral_m": case.lateral,
         "depth_m": case.depth, "speed_scale": case.scale, "reports": sum(map(len, case.plan.depths)),
         "first_line_m": initial, **{k: info[k] for k in ("wait_s", "decel_s", "peak_decel", "stop_s", "terminal_stop", *fields)},
         **{"gps_"+k: gps[k] for k in fields}, **timing(scene.gt, result),
         **{"gps_"+k: v for k, v in timing(scene.gps_gt, result).items()}}
  if case.probe is not None:
    moving_trace.verify({k: v for k, v in row.items() if k in case.probe}, case.probe)
  return row


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.csv.resolve().parent == args.reports.resolve() and args.csv.name != "factor_replay.csv"):
    parser.error("Expected separate CSV output")
  work = list(cases(args.directory, args.cache, args.reports))
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = []
    for r in pool.map(execute, work):
      rows.append(r)
      print(len(rows), r["run"], r["arm"], r["delay_s"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
