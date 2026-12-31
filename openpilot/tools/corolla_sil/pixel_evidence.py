"""Measure stereo surface warnings independently of two pedestrian detectors. No vehicle inputs."""
import argparse
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_detect, kitti_labels, kitti_motion, moving_trace, pixel_depth as pd, video_eval, view_camera

PAIRED = (15, 19, 16, 17)
BASES = ("any", "two", "recent")
COHORTS = ("all", "stopped", "moving")


def load(path, key, scale=2):
  sample = pd.LEFT[key]
  with np.load(path/f"depth_{key:04d}.npz", allow_pickle=False) as f:
    grids = f["grids"]
    if (f["scale"].item() != scale or f["left"].item() != sample.digest or f["right"].item() != pd.RIGHT[key][2]
        or not np.array_equal(f["lags"], pd.LAGS) or grids.shape != (len(pd.LAGS), len(sample.frames), len(pd.X), len(pd.Z))
        or grids.dtype != np.float32 or not np.isfinite(grids).all() or (grids < 0).any()
        or any(grids[i, :lag].any() for i, lag in enumerate(pd.LAGS))):
      raise ValueError("Unexpected source or incomplete stereo results")
  return grids


def detections(cache, key, mode):
  rows = kitti_detect.cached(cache, key, mode, sample=pd.LEFT[key])
  high = rows[rows[:, 5] >= .5]
  return np.split(high[:, 1:], np.searchsorted(high[:, 0], np.arange(1, len(pd.LEFT[key].frames))))


def matched(rows, truth):
  ids = np.arange(1, len(rows)+1)
  return video_eval.associate(rows[:, :4], rows[:, 4], ids, truth[:, 2:6]) > 0


def nearby(group):
  """Conservative AABB overlap. Vehicles and other annotated objects also invalidate an empty control."""
  radii = np.einsum("nij,nj->ni", np.abs(group.axes), group.radius)
  x, _, z = group.centers.T
  return bool(np.any((np.abs(x) <= 1.7+radii[:, 0]) & (z+radii[:, 2] >= 2.5) & (z-radii[:, 2] <= 20.5)))


def pulses(signal):
  """One boolean per frame, past and present only. Never carry between independent recordings."""
  if signal.ndim != 1 or signal.dtype != np.bool_ or not len(signal):
    raise ValueError("Expected nonempty frame flags")
  previous = np.r_[False, signal[:-1]]
  two = signal & previous
  return {"any": signal, "two": two, "recent": two | np.r_[False, two[:-1]]}


def landmarks(grid, targets):
  """Any above-threshold column near each centre. Multiple people can share support."""
  i, j = np.nonzero(grid >= pd.MIN_AREA)
  if len(targets) == 0:
    return np.array([], dtype=bool)
  dx = np.abs(targets[:, 6:7]-pd.X[i])
  dz = np.abs(targets[:, 8:9]-pd.Z[j])
  return ((dx <= .35) & (dz <= np.maximum(.75, .1*targets[:, 8:9]))).any(axis=1)


def frames(seq, motion, groups, grids, boxes):
  if len(seq.people) and len(seq.people[0]) != 11:
    raise ValueError("Expected KITTI tracking pedestrians")
  if any(len(b) != seq.frames for b in boxes):
    raise ValueError("Incomplete comparison")
  alarm = pulses(grids.max(axis=(1, 2)) >= pd.MIN_AREA)
  for t, (speed, group, grid) in enumerate(zip(motion.speed, groups, grids, strict=True)):
    truth = seq.people[seq.people[:, 0] == t]
    inside = (np.abs(truth[:, 6]) <= 1.2) & (truth[:, 8] >= 3.) & (truth[:, 8] <= 20.)
    targets = truth[inside]
    empty = not nearby(group)
    if empty and len(targets):
      raise ValueError("Inconsistent control label")
    locals_ = landmarks(grid, targets)
    row = {"frames": 1, "positive": int(inside.any()), "empty": int(empty), "no_ped": int(not len(truth)),
           "people": len(targets), "support": int(locals_.sum()), "aligned": int(locals_.any())}
    if boxes:
      first, second = [b[t] for b in boxes]
      a, b = [matched(r, truth)[inside] for r in (first, second)]
      neither = ~(a | b)
      missed = bool(len(targets) and neither.all())
      blank = bool(len(targets) and not len(first) and not len(second))
      row.update(square=int(a.sum()), faster=int(b.sum()), missed=int(neither.sum()), supported=int((neither & locals_).sum()),
                 missed_frames=int(missed), missed_aligned=int(missed and locals_.any()), blank=int(blank), blank_aligned=int(blank and locals_.any()))
    yield t, speed < .1, row, {k: bool(v[t]) for k, v in alarm.items()}


def longest(flags):
  return max((sum(1 for _ in group) for value, group in groupby(flags) if value), default=0)


def summary(key, lag, cohort, method, timeline):
  """Do not compress gaps between disjoint stopped or moving periods."""
  total = Counter()
  lost, false = [], []
  for t, stopped, row, alarms in timeline:
    valid = t >= 1 and (cohort == "all" or stopped == (cohort == "stopped"))
    signal = alarms[method]
    lost.append(valid and row["positive"] and not signal)
    false.append(valid and row["empty"] and signal)
    if not valid:
      continue
    total.update(row)
    total.update(alert=int(signal), detected=int(row["positive"] and signal),
                 empty_alert=int(row["empty"] and signal), no_ped_alert=int(row["no_ped"] and signal))
    if "missed_frames" in row:
      total.update(missed_alert=int(row["missed_frames"] and signal), blank_alert=int(row["blank"] and signal))
  columns = ("frames", "positive", "detected", "empty", "empty_alert", "no_ped", "no_ped_alert", "alert", "people", "support", "aligned")
  extra = ("square", "faster", "missed", "supported", "missed_frames", "missed_aligned", "missed_alert", "blank", "blank_aligned", "blank_alert")
  return {"seq": key, "lag": lag, "cohort": cohort, "rule": method, **{k: total[k] for k in columns},
          **{k: total[k] if key in PAIRED else None for k in extra}, "longest_loss": longest(lost), "longest_false": longest(false)}


def run(directory, cache, sparse, out):
  sequences = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, pd.LEFT)
  results, traces = [], []
  for key in pd.LEFT:
    seq = sequences[key]
    data = load(out, key)
    groups = view_camera.frames(directory, key, seq)
    boxes = [detections(cache if key in (15, 19) else sparse, key, mode) for mode in ("square", "faster")] if key in PAIRED else []
    for lag, grids in zip(pd.LAGS, data, strict=True):
      timeline = list(frames(seq, motions[key], groups, grids, boxes))
      results.extend(summary(key, lag, cohort, method, timeline) for cohort in COHORTS for method in BASES)
      if lag == 0:
        for t, stopped, row, alarms in timeline:
          if not t:
            continue
          traces.append({"seq": key, "frame": t, "still": int(stopped), "people": row["people"], "empty": row["empty"],
                         "miss": row.get("missed"), "both": row.get("missed_frames"), "near": row["support"], "added": row.get("supported"),
                         "alert": int(alarms["any"]), "lagged": int(data[1, t].max() >= pd.MIN_AREA)})
  moving_trace.write(out/"pixel_summary.csv", results)
  moving_trace.write(out/"pixel_frames.csv", traces)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--sparse", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  run(args.directory, args.cache, args.sparse, args.out)


if __name__ == "__main__":
  main()
