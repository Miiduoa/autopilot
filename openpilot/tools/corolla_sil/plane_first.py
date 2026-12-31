"""Isolate the first withheld warning at frame 901 in the already observed Faster R-CNN window."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_replay, crowd_score, factor_plane, factor_replay
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_moving, moving_eval, moving_projection, moving_replay, moving_trace
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.recovery_single import check_prefix

START, END = 900, 1058
RUNS = tuple(range(138, 144))


def variants(cloud, check):
  a, b = check.reference.proposed, check.selected
  diff = np.flatnonzero((cloud[:, 0] <= 901) & (a != b))
  if diff.shape != (1,) or cloud[diff[0], 0] != 901 or not a[diff[0]] or check.reference.original[diff[0]]:
    raise ValueError("Expected just one extra warning at frame 901")
  i = int(diff[0])
  for name, source in (("extended", a), ("plane", b)):
    for enabled in (True, False):
      mask = source.copy()
      mask[i] = enabled
      yield i, name, enabled, mask


def cases(directory, cache, reports):
  seq = kitti_labels.load(directory)[19]
  motion = kitti_motion.load(directory, keys=[19])[19]
  scene = moving_replay.window(19, START, END, seq.people, motion)
  obs = kitti_moving.track(cache, 19, "faster")
  cloud = moving_projection.points(seq.p2, obs)
  check = factor_plane.predict(cloud, motion, seq.p2, START)
  pred = check.reference
  frozen = list(variants(cloud, check))
  i = frozen[0][0]
  owner = moving_eval.owners(seq, obs)
  detail = {"frame": int(cloud[i, 0]), "track": int(cloud[i, 1]), "person": int(owner[i]),
            "x_m": float(pred.x[i]), "z_m": float(pred.z[i]), "speed": float(pred.vx[i]), "slope": float(pred.slope[i]),
            "plane_speed": float(check.speed[i]), "plane_slope": float(check.slope[i])}
  original = {int(r["run"]): r for r in bound_report.read(reports / "crossing_replay.csv") if r["extended"] == "True"}
  prior = {int(r["run"]): r for r in bound_report.read(reports / "plane_replay.csv")}
  for run in RUNS:
    ref = original[run]
    delay = int(ref["method"].split("_")[-1]) + factor_replay.LAG
    moving_trace.verify({k: ref[k] for k in ("start", "end", "source", "seq", "method", "plant")}, prior[run])
    plans = []
    for _, name, enabled, mask in frozen:
      levels = factor_replay.deliver(cloud[:, 0], mask, pred.z, START, END, delay)
      plan = Virtual(levels, False, stopped_hold=12, recheck=True)
      plans.append((name, enabled, plan))
    yield scene, plans, detail, delay, ref, prior[run]


def run(args):
  scene, plans, detail, delay, ref, prior = args
  rows = []
  base = None
  for name, enabled, plan in plans:
    trial = crossing_replay.Trial(scene, ref["plant"], plan, plan, {}, {})
    info, result, decisions = crossing_replay.execute(trial, plan)
    if base is None:
      base = result
    stamp = (1+delay)/10.
    check_prefix(result, base, stamp)
    selected = decisions[2*(1+delay)].line
    expected = detail["z_m"]-BUMPER-.30 if enabled else None
    if selected != expected:
      raise ValueError("Unexpected first stop estimate")
    if name == "extended" and enabled:
      moving_trace.verify(info, ref)
    if name == "plane" and not enabled:
      moving_trace.verify({k: v for k, v in info.items() if k in prior}, prior)
    gps = crowd_score.score(scene.gps_gt, result, -BUMPER)
    common = {k: ref[k] for k in ("run", "plant", "method")}
    fields = ("contact_id", "contact_type", "contact_s", "impact_kph")
    rows.append({**common, **detail, "rest": name, "keep": enabled, "frame901_delivery_s": stamp,
                 **{k: info[k] for k in ("wait_s", "decel_s", "peak_decel", "stop_s", "restarts", "gap_m", *fields)},
                 **{"gps_"+k: gps[k] for k in fields}})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.csv.resolve().parent == args.reports.resolve() and args.csv.name != "plane_first.csv"):
    parser.error("Expected separate CSV output")
  work = list(cases(args.directory, args.cache, args.reports))
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = []
    for group in pool.map(run, work):
      rows.extend(group)
      print(group[0]["run"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
