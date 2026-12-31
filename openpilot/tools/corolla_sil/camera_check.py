"""Frozen correlation screens on three additional KITTI stereo recordings."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_consensus as cc, camera_lag as lag, camera_stereo, kitti_motion
from openpilot.tools.corolla_sil.road_eval import write

STARTS = {3: (30,), 6: (30, 115, 200), 12: (30,)}
DURATION = 25
RESTORED = 22


def transition(views: np.ndarray, start: int, arm: str) -> dict[str, np.ndarray]:
  """25 old pairs (one or both paths) then 22 restored. No warnings feed back into the stream."""
  end = start + DURATION + RESTORED
  if start < cc.FIRST or end > len(views) or arm not in lag.ONGOING:
    raise ValueError("Bad fault placement")
  delayed = views[start-cc.FIRST:end].copy()
  for side, frames in enumerate(lag.ONGOING[arm]):
    delayed[cc.FIRST:cc.FIRST+DURATION, side] = views[start-frames:start-frames+DURATION, side]
  return cc.estimates(cc.energy(delayed, False), cc.energy(delayed, True), 0, 0)


def transient_rows(key: int, views: np.ndarray, speeds: np.ndarray):
  for start in STARTS[key]:
    for arm, (left, right) in lag.ONGOING.items():
      for method, values in transition(views, start, arm).items():
        fault, restored = values[:DURATION], values[DURATION:]
        exact = np.flatnonzero((fault != 0) & (fault == left - right))
        first = np.flatnonzero(fault)
        yield {"seq": key, "onset": start, "initial_mps": float(speeds[start]), "arm": arm, "method": method,
               "alerts": len(first), "exact": len(exact), "restored_alerts": int(np.count_nonzero(restored)),
               "first_alert": int(first[0]) if len(first) else None, "first_exact": int(exact[0]) if len(exact) else None,
               "fault_lags": " ".join(map(str, fault)), "restored_lags": " ".join(map(str, restored))}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  motion = kitti_motion.load(args.directory, STARTS)
  fixed, steps = [], []
  for key in STARTS:
    images = camera_stereo.load(args.cache, key)
    views = np.stack([lag.overlap(image, True) for image in images])
    fixed.extend(cc.summarize(key, views, motion[key].speed))
    steps.extend(transient_rows(key, views, motion[key].speed))
    del images, views
  args.out.mkdir(parents=True, exist_ok=True)
  write(args.out / "camera_check.csv", fixed)
  write(args.out / "camera_transition.csv", steps)
  print(len(fixed), len(steps))


if __name__ == "__main__":
  main()
