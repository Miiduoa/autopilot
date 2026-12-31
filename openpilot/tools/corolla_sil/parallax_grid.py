"""Recompute KITTI stereo columns over a wider region for a desktop motion audit."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import pixel_depth as pd

RADIUS = 60
X = np.arange(-RADIUS, RADIUS+1)/10.
MIDDLE = slice(RADIUS-12, RADIUS+13)


def validate(grid, key):
  if (grid.shape != (len(pd.LAGS), len(pd.LEFT[key].frames), len(X), len(pd.Z)) or grid.dtype != np.float32
      or not np.isfinite(grid).all() or np.any(grid < 0.) or grid[1, 0].any()):
    raise ValueError("Incomplete wide stereo sequence")


def load(out, key):
  with np.load(out/f"wide_{key:04d}.npz", allow_pickle=False) as saved:
    if (saved["left"].item() != pd.LEFT[key].digest or saved["right"].item() != pd.RIGHT[key][2]
        or not np.array_equal(saved["lags"], pd.LAGS) or int(saved["radius"]) != RADIUS):
      raise ValueError("Unexpected camera pair")
    grid = saved["grids"]
  validate(grid, key)
  return grid


def compare(grid, path, key):
  with np.load(path/f"depth_{key:04d}.npz", allow_pickle=False) as saved:
    if (saved["scale"].item() != 2 or saved["left"].item() != pd.LEFT[key].digest
        or saved["right"].item() != pd.RIGHT[key][2] or not np.array_equal(saved["lags"], pd.LAGS)):
      raise ValueError("Unexpected central region")
    prior = saved["grids"]
  current = grid[:, :, MIDDLE]
  if current.shape != prior.shape or prior.dtype != np.float32:
    raise ValueError("Invalid field comparison")
  np.testing.assert_array_equal(current >= pd.MIN_AREA, prior >= pd.MIN_AREA)
  np.testing.assert_allclose(current, prior, rtol=0., atol=1.1e-6)
  return int(np.count_nonzero(current != prior))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--parts", type=Path, required=True)
  parser.add_argument("--central", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--keys", type=int, nargs="+", default=list(pd.LEFT), choices=pd.LEFT)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  for k in args.keys:
    grid = pd.calculate(args.directory, args.parts, k, 2, radius=RADIUS)
    validate(grid, k)
    changed = compare(grid, args.central, k)
    np.savez_compressed(args.out/f"wide_{k:04d}.npz", grids=grid, lags=pd.LAGS, radius=RADIUS,
                        left=pd.LEFT[k].digest, right=pd.RIGHT[k][2])
    print(k, grid.shape, changed, flush=True)


if __name__ == "__main__":
  main()
