"""Offline KITTI audit. Retain signed lateral support at the R41 competing near depth, not labels."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, camera_stereo, kitti_detect, parallax_clear, parallax_edge_grid as edge
from openpilot.tools.corolla_sil import parallax_layers as layers, parallax_near_consistency as lr, pixel_depth as pd
from openpilot.tools.corolla_sil.pedestrian_eval import verified

SIDE = np.r_[-22:-12, 13:23]
INDICES = SIDE+layers.RADIUS


def isolated(row, i):
  """Only a strictly closer outer strip can override the R41 central, LR-checked result."""
  side = layers.decode(row["flank_lr"][i])
  if side is None:
    return None
  if not side < 7.5:
    raise ValueError("Unexpected near depth")
  for name in ("face", "upper_lr", "lower_lr"):
    v = layers.decode(row[name][i])
    if v is not None and v <= side:
      return None
  return side


def coordinates(mask):
  if not isinstance(mask, str) or len(mask) != 5 or any(c not in "0123456789abcdef" for c in mask) or not int(mask, 16):
    raise ValueError("Expected nonempty twenty-bit lateral support")
  return SIDE[(int(mask, 16) >> np.arange(20)) & 1 != 0]/10.


def pack(field, depth):
  if field.shape != (3, 45, len(pd.Z)) or not np.isfinite(field).all() or (field < 0).any():
    raise ValueError("Expected 3x45x69 side areas")
  u, m, l = field >= pd.MIN_AREA
  paired = m & (u | l) & (pd.Z < 8.)
  j = layers.closest(paired)
  if j is None or pd.Z[j]-.5 != depth or paired[layers.CENTER, j].any():
    raise ValueError("Inconsistent nearest flank support")
  return f"{int(paired[INDICES, j] @ (1 << np.arange(20))):05x}"


def collect(cv, directory, parts, key, signal):
  sample = pd.LEFT[key]
  selected = {i: z for i in sample.frames if (z := isolated(signal, i)) is not None}
  if not selected:
    return ""
  source = kitti_detect.images(verified(parts/f"{key:04d}.part", sample.digest), key, sample=sample)
  other = kitti_detect.images(verified(parts/f"{key:04d}.right", pd.RIGHT[key][2]), key, sample=sample, camera=3)
  left, right = camera_stereo.projections(directory/"data_tracking_calib.zip", key)
  stereo = cv.StereoSGBM_create(minDisparity=8, numDisparities=64, blockSize=5, P1=200, P2=800,
                               disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10, speckleWindowSize=15,
                               speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM)
  masks = []
  for pos, (i, depth) in enumerate(selected.items()):
    a = pd.decode(cv, source[i], sample, 2, crop_stop=edge.RIGHT_EDGE)
    b = pd.decode(cv, other[i], sample, 2, crop_stop=edge.RIGHT_EDGE)
    raw = stereo.compute(a, b)
    reverse = stereo.compute(b[:, ::-1].copy(), a[:, ::-1].copy())[:, ::-1]
    v, u, keep = lr.agree(raw, reverse)
    points = pd.xyz(2*u[keep]+96.5, 2*v[keep]+98.5, raw[v[keep], u[keep]].astype(float)/8., left, right)
    masks.append(pack(layers.areas(*points, left[0, 0]*left[1, 1]/4.), depth))
    if pos % 100 == 0:
      print(key, pos, len(selected), flush=True)
  return "".join(masks)


def unpack(row, masks):
  ids = [i for i in range(int(row["frames"])) if isolated(row, i) is not None]
  if len(masks) != 5*len(ids):
    raise ValueError("Expected a mask per competing depth")
  return {i: coordinates(masks[j*5:j*5+5]) for j, i in enumerate(ids)}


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
  for signal in bound_report.read(args.reports/"parallax_layers_signals.csv"):
    key = int(signal["seq"])
    masks = collect(cv, args.directory, args.parts, key, signal)
    rows.append({"seq": key, "samples": len(unpack(signal, masks)), "masks": masks})
  parallax_clear.write(args.out/"parallax_conflict_masks.csv", rows)


if __name__ == "__main__":
  main()
