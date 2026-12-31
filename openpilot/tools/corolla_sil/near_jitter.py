"""Offline sensitivity of the first disputed box to sub-pixel changes before anonymous tracking."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_replay, crowd_score, factor_replay, kitti_detect, kitti_labels
from openpilot.tools.corolla_sil import kitti_motion, kitti_moving, kitti_tracks, moving_projection, moving_replay, moving_trace
from openpilot.tools.corolla_sil import near_depth, video_tracker
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.recovery_single import check_prefix

LIMIT = 20
RUNS = (111, 139, 140, 142, 143)
OFFSETS = (0., -.25, .25, -.5, .5, -1., 1., -2., 2., None)


def find_row(raw, tracked, frame, identity):
  """Find a single source row for one previously emitted, anonymous detection."""
  hit = tracked[frame][tracked[frame][:, 0] == identity]
  if len(hit) != 1:
    raise ValueError("Missing or repeated anonymous observation")
  exact = np.flatnonzero((raw[:, 0] == frame) & (raw[:, 1:] == hit[0, 1:]).all(axis=1))
  if len(exact) != 1:
    raise ValueError("Ambiguous source row")
  return int(exact[0])


def perturb(raw, index, offset):
  if not 0 <= index < len(raw):
    raise ValueError("Missing detection")
  if offset is None:
    return np.delete(raw, index, axis=0)
  if not np.isfinite(offset):
    raise ValueError("Invalid offset")
  result = raw.astype(float, copy=True)
  result[index, 2] += offset
  if not 0. <= result[index, 2] < result[index, 4]:
    raise ValueError("Invalid top edge")
  return result


def track(raw, end):
  # Every preceding frame, including empty ones, is fed to a new tracker.
  return kitti_tracks.track_detections(video_tracker.Tracker("guarded", kitti_tracks.FPS), raw, end+1)


def proposals(raw, motion, p2, start, end):
  native = track(raw, end)
  cloud = moving_projection.points(p2, native)
  baseline = near_depth.factor_plane.predict(cloud, motion, p2, start)
  disputed = np.flatnonzero(baseline.reference.proposed & ~baseline.selected)
  if not len(disputed):
    raise ValueError("No disagreement in study window")
  first = disputed[0]
  frame, uid = map(int, cloud[first, :2])
  if np.count_nonzero(cloud[disputed, 0] == frame) != 1:
    raise ValueError("Expected a single first disputed box")
  index = find_row(raw, native, frame, uid)
  for offset in OFFSETS:
    changed = perturb(raw, index, offset)
    tracked = track(changed, end)
    samples = moving_projection.points(p2, tracked)
    check = near_depth.factor_plane.predict(samples, motion, p2, start)
    result = near_depth.restore(check, samples[:, 4], LIMIT)
    pred = result.reference
    before = samples[:, 0] < frame
    np.testing.assert_array_equal(samples[before], cloud[cloud[:, 0] < frame])
    info = {"frame": frame, "track": uid, "top_shift_px": offset, "removed": offset is None, "observed_track": None,
            "height_px": None, "camera_z_m": None, "origin_z_m": None, "x_m": None, "speed": None, "slope": None,
            "original": False, "extended": False, "plane": False, "selected": False}
    if offset is not None:
      match = np.flatnonzero((tracked[frame][:, 1:] == changed[index, 1:]).all(axis=1))
      if len(match) != 1:
        raise ValueError("Changed observation lost or ambiguous")
      identity = int(tracked[frame][match[0], 0])
      i, = np.flatnonzero((samples[:, 0] == frame) & (samples[:, 1] == identity))
      info.update(observed_track=identity, height_px=changed[index, 4]-changed[index, 2],
                  camera_z_m=samples[i, 4], origin_z_m=pred.z[i], x_m=pred.x[i], speed=pred.vx[i], slope=pred.slope[i],
                  original=bool(pred.original[i]), extended=bool(pred.proposed[i]), plane=bool(check.selected[i]),
                  selected=bool(result.selected[i]))
    yield info, samples[:, 0], result.selected, pred.z


def cases(directory, cache, reports):
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=[15, 19])
  prior = {int(r["run"]): r for r in bound_report.read(reports / "crossing_replay.csv") if r["extended"] == "True"}
  histories = {}
  for run in RUNS:
    ref = prior[run]
    key, start, end = (int(ref[k]) for k in ("seq", "start", "end"))
    scene = moving_replay.window(key, start, end, labels[key].people, motions[key])
    delay = int(ref["method"].split("_")[-1]) + factor_replay.LAG
    if ref["source"] != "faster":
      raise ValueError("Expected Faster R-CNN detector")
    if (key, start, end) not in histories:
      raw = kitti_detect.cached(cache, key, "faster", sample=kitti_moving.SAMPLES[key])
      histories[key, start, end] = list(proposals(raw, motions[key], labels[key].p2, start, end))
    work = []
    for info, frames, mask, depths in histories[key, start, end]:
      levels = factor_replay.deliver(frames, mask, depths, start, end, delay)
      work.append((info, Virtual(levels, False, stopped_hold=12, recheck=True)))
    yield run, scene, ref["plant"], delay, work


def replay(args):
  run, scene, plant, delay, work = args
  rows = []
  cache = {}
  base = work[0][1]
  for info, plan in work:
    tick = info["frame"] - scene.start + delay
    if plan.depths[:tick] != base.depths[:tick] or not 0 <= tick < len(plan):
      raise ValueError("Earlier reports changed or modified report not deliverable")
    if plan not in cache:
      trial = crossing_replay.Trial(scene, plant, plan, plan, {}, {})
      cache[plan] = crossing_replay.execute(trial, plan)
    metrics, result, _ = cache[plan]
    check_prefix(result, cache[base][1], tick/10.)
    gps = crowd_score.score(scene.gps_gt, result, -BUMPER)
    different = [j for j, (a, b) in enumerate(zip(base.depths, plan.depths, strict=True)) if a != b]
    contact = ("contact_id", "contact_type", "contact_s", "impact_kph")
    rows.append({"run": run, "plant": plant, "delay_s": delay/10., "limit_m": LIMIT, **info,
                 "delivered_diff": len(different), "later_diff": sum(j > tick for j in different),
                 "first_diff_s": different[0]/10. if different else None,
                 **{k: metrics[k] for k in ("wait_s", "decel_s", "peak_decel", "stop_s", "restarts", "gap_m", *contact)},
                 **{"gps_"+k: gps[k] for k in contact}})
  return rows, len(cache)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.csv.resolve().parent == args.reports.resolve() and args.csv.name != "near_jitter.csv"):
    parser.error("Expected separate CSV output")
  work = list(cases(args.directory, args.cache, args.reports))
  rows = []
  with ProcessPoolExecutor(args.jobs) as pool:
    for group, count in pool.map(replay, work):
      rows.extend(group)
      print(group[0]["run"], count, flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
