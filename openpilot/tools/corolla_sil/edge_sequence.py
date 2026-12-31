"""Stress the offline edge predictor with image-space errors before anonymous tracking."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_replay, edge_replay, edge_support, factor_plane, factor_replay, kitti_detect
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_moving, moving_projection, moving_replay, moving_trace
from openpilot.tools.corolla_sil import near_jitter, plane_replay
from openpilot.tools.corolla_sil.moving_gate import Virtual

RUNS = (108, 111, 139, 140, 142, 143)
REFERENCE = ("native", "single", "absent", "frame")
SEQUENCES = ("up", "down", "odd", "even", "pulse", "seed7", "seed41")
ALL_MODES = REFERENCE + SEQUENCES


def vary(raw, index, start, end, mode):
  """Modify only the top ordinate, except for the two removal controls."""
  if mode not in ALL_MODES or not 0 <= index < len(raw) or not 0 <= start <= raw[index, 0] <= end:
    raise ValueError("Unknown error or missing anchor")
  frame = raw[:, 0].astype(int)
  if mode == "frame":
    return raw[frame != frame[index]].copy()
  if mode in REFERENCE:
    return near_jitter.perturb(raw, index, {"native": 0., "single": 2., "absent": None}[mode])
  changed = raw.astype(float, copy=True)
  # Include the five frames of possible pre-window regression history.
  rows = (frame >= start-5) & (frame <= end)
  f = frame[rows]
  if mode.startswith("seed"):
    shift = np.random.default_rng(int(mode[4:])).integers(-2, 3, size=len(f))
  elif mode in ("odd", "even"):
    shift = np.where(f % 2 == int(mode == "odd"), 2., -2.)
  elif mode == "pulse":
    shift = np.where((f-start) % 6 < 3, 2., 0.)
  else:
    shift = -2. if mode == "up" else 2.
  # Maintain a positive box height, including for detections touching the top edge.
  changed[rows, 2] = np.clip(changed[rows, 2]+shift, 0., np.nextafter(changed[rows, 4], 0.))
  return changed


def anchor(raw, motion, p2, start, end):
  """Reproduce the first disagreement of near_jitter, without person labels."""
  tracked = near_jitter.track(raw, end)
  points = moving_projection.points(p2, tracked)
  base = factor_plane.predict(points, motion, p2, start)
  disputed = np.flatnonzero(base.reference.proposed & ~base.selected)
  if not len(disputed):
    raise ValueError("Missing first disputed report")
  frame, uid = map(int, points[disputed[0], :2])
  if np.count_nonzero(points[disputed, 0] == frame) != 1:
    raise ValueError("Ambiguous first report")
  return near_jitter.find_row(raw, tracked, frame, uid)


def history(raw, motion, p2, start, end, index, mode):
  changed = vary(raw, index, start, end, mode)
  count = len(raw)-len(changed)
  altered = count or int(np.count_nonzero(raw[:, 2] != changed[:, 2]))
  tracked = near_jitter.track(changed, end)
  cloud = moving_projection.points(p2, tracked)
  decision = edge_support.predict(cloud, motion, p2, start)
  original = decision.base
  frame = int(raw[index, 0])
  row = {"mode": mode, "anchor": frame, "altered": altered, "deleted": count}
  active = (cloud[:, 0] >= start) & (cloud[:, 0] <= end)
  row.update(tracked=int(active.sum()), ids=len(np.unique(cloud[active, 1])))
  single = mode not in ("frame", "absent")
  hit = None
  if single:
    match = np.flatnonzero((tracked[frame][:, 1:] == changed[index, 1:]).all(axis=1))
    if len(match) > 1:
      raise ValueError("Ambiguous tracked detection")
    if len(match):
      uid = tracked[frame][match[0], 0]
      hit, = np.flatnonzero((cloud[:, 0] == frame) & (cloud[:, 1] == uid))
  row.update(anchor_track=int(cloud[hit, 1]) if hit is not None else None,
             anchor_prior=hit is not None and bool(original.selected[hit]),
             anchor_edge=hit is not None and bool(decision.selected[hit]))
  return row, cloud[:, 0], original.reference.z, (original.selected, decision.selected)


def cases(directory, cache, reports):
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=[15, 19])
  prior = edge_replay.prior(reports / "near_replay.csv")
  windows = {}
  for run in RUNS:
    ref = prior[str(run)]
    key, start, end = (int(ref[k]) for k in ("seq", "start", "end"))
    if ref["source"] != "faster":
      raise ValueError("Unexpected detector")
    seq = labels[key]
    motion = motions[key]
    scene = moving_replay.window(key, start, end, seq.people, motion)
    delay = int(ref["method"].split("_")[-1]) + factor_replay.LAG
    if (key, start, end) not in windows:
      raw = kitti_detect.cached(cache, key, "faster", sample=kitti_moving.SAMPLES[key])
      index = anchor(raw, motion, seq.p2, start, end)
      windows[key, start, end] = [history(raw, motion, seq.p2, start, end, index, mode) for mode in ALL_MODES]
    for info, frames, z, masks in windows[key, start, end]:
      levels = [factor_replay.deliver(frames, mask, z, start, end, delay) for mask in masks]
      plans = [Virtual(s, False, stopped_hold=12, recheck=True) for s in levels]
      yield run, info, delay, ref, crossing_replay.Trial(scene, ref["plant"], plans[0], plans[1], {}, {})


def replay(args):
  run, info, delay, ref, trial = args
  counts = plane_replay.count((trial.old.depths, trial.old.depths, trial.new.depths))
  prior = crossing_replay.execute(trial, trial.old)
  if info["mode"] == "native":
    moving_trace.verify({k: prior[0][k] for k in edge_replay.FIELDS}, ref)
  first, edge = edge_replay.compare(trial, trial.new, trial.old, prior)
  score = edge_replay.outcomes(trial.scene, prior, edge)
  return {"run": run, "plant": trial.plant, "delay_s": delay/10., **info, "prior_boxes": counts["original_boxes"],
          "added_boxes": counts["extended_extra"], "first_s": first,
          **{"prior_"+k: prior[0][k] for k in edge_replay.FIELDS}, **score,
          **edge_replay.rear(prior, edge, score["common_end_s"])}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.csv.resolve().parent == args.reports.resolve() and args.csv.name != "edge_sequence.csv"):
    parser.error("Expected separate CSV output")
  work = list(cases(args.directory, args.cache, args.reports))
  rows = []
  with ProcessPoolExecutor(args.jobs) as pool:
    for row in pool.map(replay, work):
      rows.append(row)
      print(len(rows), row["run"], row["mode"], row["first_s"], row["impact_kph"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
