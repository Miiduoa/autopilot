"""Near-stop KITTI paired-image audit. No semantic labels, boxes, planning or vehicle controls."""
import argparse
import csv
from importlib import import_module
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_stereo, kitti_detect, kitti_motion, parallax_clear as pc, parallax_edge_grid as edge
from openpilot.tools.corolla_sil import pixel_depth as pd
from openpilot.tools.corolla_sil.pedestrian_eval import verified

SLOW = .1
BOTTOM = 368.5
DEPTHS = np.arange(2.5, 8.01, .5)
LATERAL = np.arange(-12, 13, 4)/10.
SHAPE = (len(DEPTHS)-1, len(LATERAL)-1)


def code(mask):
  if mask.shape != SHAPE or mask.dtype != bool:
    raise ValueError("Expected a Boolean near-field grid")
  return format(int("".join(map(str, mask.astype(int).ravel())), 2), "017x")


def unpack(value):
  if len(value) != 17 or any(c not in "0123456789abcdef" for c in value) or int(value, 16) >= 1 << np.prod(SHAPE).item():
    raise ValueError("Invalid near-field evidence")
  return np.array(list(format(int(value, 16), "066b"))).reshape(SHAPE) == "1"


def cells(x, y, z):
  """Encode evidence on the camera XZ plane. Projected cells can receive both low and elevated points."""
  if x.ndim != 1 or x.shape != y.shape or y.shape != z.shape or not np.isfinite([x, y, z]).all() or np.any(z <= 0.):
    raise ValueError("Invalid projected points")
  keep = (x >= LATERAL[0]) & (x < LATERAL[-1]) & (z >= DEPTHS[0]) & (z < DEPTHS[-1])
  ix = np.searchsorted(LATERAL, x[keep], side="right")-1
  iz = np.searchsorted(DEPTHS, z[keep], side="right")-1
  index = ix+iz*SHAPE[1]

  def layer(low, high):
    use = (y[keep] >= low) & (y[keep] < high)
    counts = np.bincount(index[use], minlength=np.prod(SHAPE).item()).reshape(SHAPE)
    nearest = round(float(np.min(z[keep][use])), 4) if use.any() else None
    return code(counts >= pc.DEEP), nearest

  floor, first = layer(1.35, 2.05)
  raised, obstacle = layer(-.15, 1.15)
  return {"low": floor, "high": raised, "low_m": first, "high_m": obstacle}


def measure(raw, left, right, prior):
  if raw.shape != (136, 560) or raw.dtype != np.int16:
    raise ValueError("Unexpected SGBM output")
  v, u = np.nonzero(raw >= 128)
  if len(u) and (u.min() < 72 or raw.max() > 71*16):
    raise ValueError("Unexpected valid horizontal region or disparity range")
  points = pd.xyz(2*u+96.5, 2*v+98.5, raw[v, u].astype(float)/8., left, right)
  if pc.support(*points, left[0, 0]*left[1, 1]/4.) != prior:
    raise ValueError("Disagrees with original surface measurement")
  return cells(*points)


def views(directory, parts, key, wanted, prior, *, audit=None):
  cv = import_module("cv2")
  cv.setNumThreads(1)
  cv.ocl.setUseOpenCL(False)
  sample = pd.LEFT[key]
  source = kitti_detect.images(verified(parts/f"{key:04d}.part", sample.digest), key, sample=sample)
  other = kitti_detect.images(verified(parts/f"{key:04d}.right", pd.RIGHT[key][2]), key, sample=sample, camera=3)
  left, right = camera_stereo.projections(directory/"data_tracking_calib.zip", key)
  stereo = cv.StereoSGBM_create(minDisparity=8, numDisparities=64, blockSize=5, P1=200, P2=800,
                               disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10, speckleWindowSize=15,
                               speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM)
  origin = pc.arrivals(len(sample.frames))
  for t in np.flatnonzero(wanted):
    i = origin[t]
    if i < 0:
      continue
    a = pd.decode(cv, source[i], sample, 2, crop_stop=edge.RIGHT_EDGE)
    b = pd.decode(cv, other[i], sample, 2, crop_stop=edge.RIGHT_EDGE)
    raw = stereo.compute(a, b)
    values = measure(raw, left, right, pc.View(*(int(field[t]) for field in prior)))
    if audit is not None:
      values = audit(t, raw, stereo.compute(b[:, ::-1].copy(), a[:, ::-1].copy())[:, ::-1], left, right, values)
    yield {"seq": key, "t": t, "source": i, **values}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  for field in ("parts", "reports", "out"):
    cli.add_argument("--"+field, type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  motions = kitti_motion.load(args.directory, pd.LEFT)
  with (args.reports/"parallax_clear_views.csv").open() as file:
    old = {int(r["seq"]): [r[name].split("|") for name in ("near", "far", "obstruction")] for r in csv.DictReader(file)}
  rows = []
  for key, m in motions.items():
    wanted = (m.speed < SLOW) & (np.arange(len(m.speed)) > 0)
    if wanted.any():
      rows.extend(views(args.directory, args.parts, key, wanted, old[key]))
    print(key, len(rows), flush=True)
  pc.write(args.out/"parallax_near_views.csv", rows)


if __name__ == "__main__":
  main()
