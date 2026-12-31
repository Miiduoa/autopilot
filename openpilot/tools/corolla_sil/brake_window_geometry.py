"""Post-hoc lateral occupancy for the first KITTI 0015 approach. Never consumed by the SIL."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, moving_replay, moving_trace, occupancy_time
from openpilot.tools.corolla_sil.crowd_score import EPS, HIGH, LOW


def intervals(track: np.ndarray) -> list[dict]:
  """Combine consecutive 10 Hz label segments clipped to the lateral strip.

  Preserve isolated observations and split on gaps. The forward bounds are
  over the entire clipped segment, not merely the native annotation times.
  """
  if track.ndim != 2 or track.shape[1] != 3 or not len(track) or not np.isfinite(track).all():
    raise ValueError("Expected one finite frame/X/Z track")
  frames, x, z = track.T
  if np.any(frames < 0.) or np.any(frames != np.floor(frames)) or np.any(np.diff(frames) <= 0.):
    raise ValueError("Expected distinct, increasing frame numbers")
  next_frame = np.r_[np.diff(frames) == 1., False]
  after = np.arange(len(track)) + next_frame
  a, b = occupancy_time.slab(x, x[after], LOW[0], HIGH[0])
  result = []
  for i in np.flatnonzero(a <= b + EPS):
    f = np.array([a[i], max(a[i], b[i])])
    t0, t1 = (frames[i] + f*next_frame[i])/10.
    z0, z1 = z[i] + f*(z[after[i]]-z[i])
    left = a[i] <= EPS and (i == 0 or not next_frame[i-1])
    right = not next_frame[i]
    if result and t0 <= result[-1]["end_s"] + EPS:
      row = result[-1]
      row.update(end_s=float(t1), min_m=float(min(row["min_m"], z0, z1)), max_m=float(max(row["max_m"], z0, z1)),
                 right_censored=bool(right))
    else:
      result.append({"begin_s": float(t0), "end_s": float(t1), "begin_z_m": float(z0), "min_m": float(min(z0, z1)),
                     "max_m": float(max(z0, z1)), "left_censored": bool(left), "right_censored": bool(right)})
  return result


def rows(directory: Path):
  key, start, end = 15, 30, 165
  seq = kitti_labels.load(directory)[key]
  motion = kitti_motion.load(directory, keys=[key])[key]
  scene = moving_replay.window(key, start, end, seq.people, motion)
  for pose, gt in (("integrated", scene.gt), ("gps", scene.gps_gt)):
    for person in np.unique(gt[:, 1]):
      track = gt[gt[:, 1] == person][:, [0, 6, 8]]
      for event in intervals(track):
        yield {"seq": key, "start": start, "end": end, "pose": pose, "person": int(person),
               "label_s": float(track[0, 0])/10., **event}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected a CSV path")
  moving_trace.write(args.csv, list(rows(args.directory)))


if __name__ == "__main__":
  main()
