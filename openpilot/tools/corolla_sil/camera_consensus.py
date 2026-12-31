"""Retrospective comparisons for sustained relative delay, scored on a common causal horizon."""
import argparse
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from openpilot.tools.corolla_sil import camera_lag as lag, camera_stereo, kitti_motion
from openpilot.tools.corolla_sil.road_eval import write

LONG = 18
TRIM = 3
FIRST = TRIM + LONG + lag.HISTORY
OFFSETS = (0, *(s * i for i in range(1, lag.HISTORY + 1) for s in (1, -1)))


def energy(images: np.ndarray, bands: bool) -> np.ndarray:
  """Temporal change averaged over entire horizontal bands or the original 8x8 grid."""
  if images.ndim != 4 or images.shape[1:] != (2, 128, 256) or images.dtype != np.uint8:
    raise ValueError("Expected aligned overlap samples")
  block = (16, 8, 1, 256) if bands else (8, 16, 8, 32)
  return np.abs(np.diff(images.astype(np.int16), axis=0)).reshape(len(images)-1, 2, *block).mean(axis=(3, 5))


def classify(changes: np.ndarray, length: int) -> np.ndarray:
  """One signed estimate per eligible frame. Zero means no alert, including uncertain cases."""
  if length not in (lag.WINDOW, LONG) or len(changes) < length + lag.HISTORY:
    raise ValueError("Insufficient history or unsupported window")
  window = sliding_window_view(changes, length, axis=0)
  delta = (window - window.mean(axis=-1, keepdims=True)).reshape(len(window), 2, -1)
  norms = np.linalg.norm(delta, axis=-1, keepdims=True)
  unit = delta / np.where(norms > 0., norms, 1.)
  scores = []
  n = len(unit) - lag.HISTORY
  for shift in OFFSETS:
    start_l = lag.HISTORY + min(shift, 0)
    start_r = lag.HISTORY - max(shift, 0)
    scores.append(np.sum(unit[start_l:start_l+n, 0] * unit[start_r:start_r+n, 1], axis=1))
  best = np.argmax(scores, axis=0)
  peak = np.max(scores, axis=0)
  return np.where((peak >= .6) & (peak - scores[0] >= .15), np.asarray(OFFSETS)[best], 0)


def vote(short: np.ndarray) -> np.ndarray:
  """At least 8 of the last 12 short windows must signal the very same signed lag."""
  history = sliding_window_view(short, 12)
  winners = np.zeros(len(history), dtype=int)
  for offset in OFFSETS[1:]:
    winners[(history == offset).sum(axis=1) >= 8] = offset
  return winners


def estimates(grids: np.ndarray, bands: np.ndarray, left: int, right: int) -> dict[str, np.ndarray]:
  if left not in range(TRIM + 1) or right not in range(TRIM + 1) or len(grids) != len(bands):
    raise ValueError("Invalid delays or unequal recordings")

  def pair(signals: np.ndarray) -> np.ndarray:
    n = len(signals) - TRIM
    return np.stack((signals[TRIM-left:TRIM-left+n, 0], signals[TRIM-right:TRIM-right+n, 1]), axis=1)

  grid = pair(grids)
  short = classify(grid, lag.WINDOW)
  margin = LONG - lag.WINDOW
  return {"short": short[margin:], "vote": vote(short)[margin-11:], "long": classify(grid, LONG),
          "bands": classify(pair(bands), LONG)}


def summarize(key: int, views: np.ndarray, speed: np.ndarray) -> list[dict]:
  if len(views) != len(speed) or len(speed) <= FIRST or not np.isfinite(speed).all():
    raise ValueError("Missing motion data")
  grids, bands = energy(views, False), energy(views, True)
  rows = []
  for arm, (left, right) in lag.ONGOING.items():
    methods = estimates(grids, bands, left, right)
    for name, predicted in methods.items():
      for near in (False, True):
        frames = np.flatnonzero((speed[FIRST:] < .1) == near)
        alerts = frames[predicted[frames] != 0]
        right_lag = alerts[predicted[alerts] == left - right]
        rows.append({"seq": key, "arm": arm, "near_stop": near, "method": name, "frames": len(frames),
                     "alerts": len(alerts), "exact": len(right_lag), "other": len(alerts) - len(right_lag),
                     "first_alert": int(alerts[0]) + FIRST if len(alerts) else None,
                     "first_exact": int(right_lag[0]) + FIRST if len(right_lag) else None})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Use a separate CSV output")
  motion = kitti_motion.load(args.directory, lag.STARTS)
  rows = []
  for key in lag.STARTS:
    images = camera_stereo.load(args.cache, key)
    views = np.stack([lag.overlap(image, True) for image in images])
    rows.extend(summarize(key, views, motion[key].speed))
    del images, views
  write(args.csv, rows)
  print(len(rows), "paired group counts")


if __name__ == "__main__":
  main()
