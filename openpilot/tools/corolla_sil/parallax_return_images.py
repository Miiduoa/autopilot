"""Rebuild additional signed stereo peaks at the R42 competing exposures. Labels are never loaded."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, camera_stereo, kitti_detect, parallax_clear, parallax_conflict_images as masks
from openpilot.tools.corolla_sil import parallax_edge_grid as edge, parallax_layers as layers, parallax_near_consistency as lr
from openpilot.tools.corolla_sil import parallax_motion as motion, pixel_depth as pd
from openpilot.tools.corolla_sil.pedestrian_eval import verified

RADIUS = layers.RADIUS
SPAN = slice(motion.pg.RADIUS-RADIUS, motion.pg.RADIUS+RADIUS+1)


def encode(field):
  """Keep non-overlapping maxima in descending support order in the R41 lateral crop."""
  if field.shape != (2*RADIUS+1, len(pd.Z)):
    raise ValueError("Unexpected depth profile")
  expanded = np.zeros((len(motion.pg.X), len(pd.Z)))
  expanded[SPAN] = field
  peaks = motion.peaks(expanded)
  return "".join(layers.ALPHABET[round(10*x)+RADIUS]+layers.encode(round(4*z)-12) for x, _, z in peaks)


def decode(code):
  if len(code) % 2:
    raise ValueError("Incomplete peak")
  grid = np.zeros((len(motion.pg.X), len(pd.Z)))
  for n in range(0, len(code), 2):
    i = layers.ALPHABET.index(code[n])
    j = layers.ALPHABET.index(code[n+1])
    if i > 2*RADIUS or j >= len(pd.Z):
      raise ValueError("Invalid peak location")
    # Only the rank is used by motion.peaks. The original area is intentionally not retained.
    grid[SPAN, :][i, j] = pd.MIN_AREA + 1./(n+1)
  if encode(grid[SPAN]) != code:
    raise ValueError("Duplicate or overlapping peak")
  return grid


def collect(cv, directory, parts, key, fields):
  if not fields:
    return "", ""
  sample = pd.LEFT[key]
  src = kitti_detect.images(verified(parts/f"{key:04d}.part", sample.digest), key, sample=sample)
  other = kitti_detect.images(verified(parts/f"{key:04d}.right", pd.RIGHT[key][2]), key, sample=sample, camera=3)
  left, right = camera_stereo.projections(directory/"data_tracking_calib.zip", key)
  stereo = cv.StereoSGBM_create(minDisparity=8, numDisparities=64, blockSize=5, P1=200, P2=800,
                               disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10, speckleWindowSize=15,
                               speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM)
  tall, adjacent = [], []
  for pos, (i, (side, xs)) in enumerate(fields.items()):
    a = pd.decode(cv, src[i], sample, 2, crop_stop=edge.RIGHT_EDGE)
    b = pd.decode(cv, other[i], sample, 2, crop_stop=edge.RIGHT_EDGE)
    raw = stereo.compute(a, b)
    reverse = stereo.compute(b[:, ::-1].copy(), a[:, ::-1].copy())[:, ::-1]
    v, u, keep = lr.agree(raw, reverse)
    points = pd.xyz(2*u[keep]+96.5, 2*v[keep]+98.5, raw[v[keep], u[keep]].astype(float)/8., left, right)
    profile = layers.areas(*points, left[0, 0]*left[1, 1]/4.)
    np.testing.assert_array_equal(xs, masks.coordinates(masks.pack(profile, side)))
    top, mid, low = profile
    adjacent.append(encode(np.minimum(mid, np.maximum(top, low))))
    tall.append(encode(profile.min(axis=0)))
    if pos % 100 == 0:
      print(key, pos, len(fields), flush=True)
  return ".".join(tall), ".".join(adjacent)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for arg in ("parts", "reports", "out"):
    parser.add_argument("--"+arg, type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  cv = import_module("cv2")
  cv.setNumThreads(1)
  cv.ocl.setUseOpenCL(False)
  rows = []
  previous = {r["seq"]: r["masks"] for r in bound_report.read(args.reports/"parallax_conflict_masks.csv")}
  for signal in bound_report.read(args.reports/"parallax_layers_signals.csv"):
    key = int(signal["seq"])
    xs = masks.unpack(signal, previous.pop(str(key)))
    fields = {i: (masks.isolated(signal, i), items) for i, items in xs.items()}
    tall, pair = collect(cv, args.directory, args.parts, key, fields)
    rows.append({"seq": key, "n": len(fields), "tall": tall, "pair": pair})
  if previous:
    raise ValueError("Unexpected R42 measurements")
  parallax_clear.write(args.out/"parallax_return_peaks.csv", rows)


if __name__ == "__main__":
  main()
