"""Replay the same motion comparison on the 1216 crop. Send a small NPZ via a pipe only."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

from openpilot.tools.corolla_sil import camera_lag, camera_stereo, kitti_detect, parallax_edge_grid as edge
from openpilot.tools.corolla_sil import parallax_grid as pg, pixel_depth as pd
from openpilot.tools.corolla_sil.pedestrian_eval import verified

CASES = ("clean", "late", "blocks")
LENGTH = camera_lag.HISTORY+camera_lag.WINDOW


def offsets(n, case):
  """Synthetic right exposures. A missing packet at startup is marked -1 in the source stream."""
  if case not in CASES or n < 2:
    raise ValueError("Invalid stream")
  t = np.arange(n)
  return t-(t % 40 >= 20) if case == "blocks" else t-int(case == "late")


def change(a, b):
  if a.dtype != np.uint8 or b.dtype != np.uint8 or a.shape != (136, 560) or a.shape != b.shape:
    raise ValueError("Expected rectified half-size crops")
  return np.abs(a.astype(np.int16)-b).reshape(8, 17, 8, 70).mean(axis=(1, 3))


def detect(pairs):
  """An estimate at t may only see arrivals through t. None means a missing pair."""
  history = []
  previous = None
  for pair in pairs:
    if pair is None or previous is None:
      history.clear()
    else:
      history.append(np.stack([change(a, b) for a, b in zip(pair, previous, strict=True)]))
      history = history[-LENGTH:]
    previous = pair
    estimate = 0
    if len(history) == LENGTH:
      lag, peak, zero = camera_lag.comparison(np.stack(history))
      if peak >= .6 and peak-zero >= .15:
        estimate = lag
    yield estimate


def decode(cv, root, key, camera):
  sample = pd.LEFT[key]
  suffix, digest = ("part", sample.digest) if camera == 2 else ("right", pd.RIGHT[key][2])
  data = verified(root/f"{key:04d}.{suffix}", digest)
  images = kitti_detect.images(data, key, sample=sample, camera=camera)
  return np.stack([pd.decode(cv, images[t], sample, 2, crop_stop=edge.RIGHT_EDGE) for t in sample.frames])


def generate(cv, directory, parts, key):
  left, right = (decode(cv, parts, key, camera) for camera in (2, 3))
  n = len(left)
  estimates, reverse = [], set()
  for case in CASES:
    stamps = offsets(n, case)
    readings = detect(None if r < 0 else (left[t], right[r]) for t, r in enumerate(stamps))
    result = np.fromiter(readings, dtype=np.int8, count=n)
    estimates.append(result)
    # A false lag estimate can request L[t-1],R[t]. Recompute that pair rather than silently using a clean pair.
    reverse.update(np.flatnonzero((result == -1) & (stamps == np.arange(n))))
  ids = np.array(sorted(reverse), dtype=int)
  grids = np.zeros((len(ids), len(pg.X), len(pd.Z)), dtype=np.float32)
  matrices = camera_stereo.projections(directory/"data_tracking_calib.zip", key)
  stereo = cv.StereoSGBM_create(minDisparity=8, numDisparities=64, blockSize=5, P1=200, P2=800,
                               disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10, speckleWindowSize=15,
                               speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM)
  for j, t in enumerate(ids):
    grids[j] = pd.surfaces(stereo.compute(left[t-1], right[t]), *matrices, 2, radius=pg.RADIUS)
  print("decoded", key, n, "reverse pairs", len(ids), file=sys.stderr, flush=True)
  return {f"lag{key}": np.stack(estimates), f"ids{key}": ids, f"reverse{key}": grids,
          f"left{key}": pd.LEFT[key].digest, f"right{key}": pd.RIGHT[key][2]}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--parts", type=Path, required=True)
  args = parser.parse_args()
  if sys.stdout.isatty():
    parser.error("Pipe into parallax_audit_timing")
  cv = import_module("cv2")
  cv.setNumThreads(1)
  cv.ocl.setUseOpenCL(False)
  payload = {}
  for key in pd.LEFT:
    payload.update(generate(cv, args.directory, args.parts, key))
  np.savez_compressed(sys.stdout.buffer, **payload)


if __name__ == "__main__":
  main()
