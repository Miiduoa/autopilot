"""Sensitivity of image-only surface warnings to area threshold and incorrect attribution."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, moving_trace, pixel_depth as pd, pixel_evidence as pe, view_camera

LEVELS = (.015, pd.MIN_AREA, .06)
CHECKS = {6: (97, 185, *range(231, 248)), 14: tuple(range(49, 68)), 19: (608, 648, 660, 930, 970, 975, 989, 1022)}


def peak(grid, targets, left):
  i, j = np.unravel_index(grid.argmax(), grid.shape)
  x, z = pd.X[i], pd.Z[j]
  uvw = left @ np.array([x, .45, z, 1.])
  close = (np.abs(targets[:, 6]-x) <= .35) & (np.abs(targets[:, 8]-z) <= np.maximum(.75, .1*targets[:, 8]))
  return {"area": float(grid[i, j]), "x_m": float(x), "z_m": float(z), "u": float(uvw[0]/uvw[2]),
          "v": float(uvw[1]/uvw[2]), "near": int(close.any())}


def sequence(seq, groups, grids):
  for t, grid in enumerate(grids):
    if not t:
      continue
    p = seq.people[seq.people[:, 0] == t]
    targets = p[(np.abs(p[:, 6]) <= 1.2) & (p[:, 8] >= 3.) & (p[:, 8] <= 20.)]
    row = {"frame": t, "people": len(targets), "empty": int(not pe.nearby(groups[t]))}
    if not grid.any():
      yield {**row, "area": 0., "x_m": None, "z_m": None, "u": None, "v": None, "near": 0}
    else:
      yield {**row, **peak(grid, targets, seq.p2)}


def stats(key, lag, rows, threshold):
  alert = np.array([r["area"] for r in rows], dtype=np.float32) >= threshold
  present = np.array([r["people"] > 0 for r in rows])
  negative = np.array([r["empty"] for r in rows], dtype=bool)
  correct = np.array([r["near"] for r in rows], dtype=bool)
  return {"seq": key, "lag": lag, "threshold": threshold, "frames": len(rows), "positive": int(present.sum()),
          "alert": int(alert.sum()), "detected": int((alert & present).sum()), "peak_near": int((alert & correct).sum()),
          "empty": int(negative.sum()), "empty_alert": int((alert & negative).sum()),
          "loss": pe.longest(present & ~alert), "false": pe.longest(negative & alert)}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  sequences = kitti_labels.load(args.directory)
  totals, samples = [], []
  for k in pd.LEFT:
    seq = sequences[k]
    groups = view_camera.frames(args.directory, k, seq)
    for lag, grids in zip(pd.LAGS, pe.load(args.out, k), strict=True):
      rows = list(sequence(seq, groups, grids))
      totals.extend(stats(k, lag, rows, threshold) for threshold in LEVELS)
      samples.extend({"seq": k, "lag": lag, **r} for r in rows if r["frame"] in CHECKS.get(k, ()))
  moving_trace.write(args.out/"pixel_peaks.csv", totals)
  moving_trace.write(args.out/"pixel_samples.csv", samples)


if __name__ == "__main__":
  main()
