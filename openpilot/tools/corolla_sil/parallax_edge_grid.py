"""Isolated half-scale stereo cache for the 1216 px crop boundary experiment."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import parallax_grid as pg, pixel_depth as pd

RIGHT_EDGE = 1216


def path(directory, key):
  return directory/f"edge_{key:04d}.npz"


def save(directory, key, data):
  pg.validate(data, key)
  # Never replace a previous result, even through a symlink.
  with path(directory, key).open("xb") as out:
    np.savez_compressed(out, grids=data, scale=2, radius=pg.RADIUS, lags=pd.LAGS, edge=RIGHT_EDGE,
                        left=pd.LEFT[key].digest, right=pd.RIGHT[key][2])


def load(directory, key):
  with np.load(path(directory, key), allow_pickle=False) as saved:
    if (saved["scale"].item() != 2 or saved["radius"].item() != pg.RADIUS or saved["edge"].item() != RIGHT_EDGE or
        saved["left"].item() != pd.LEFT[key].digest or saved["right"].item() != pd.RIGHT[key][2] or
        not np.array_equal(saved["lags"], pd.LAGS)):
      raise ValueError("Unexpected stereo crop or source")
    grid = saved["grids"]
  pg.validate(grid, key)
  return grid


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--parts", type=Path, required=True)
  parser.add_argument("--prior", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.out.resolve() == args.prior.resolve():
    parser.error("Use a new cache directory")
  args.out.mkdir(exist_ok=True, parents=True)
  for key in sorted(pd.LEFT, key=lambda k: (k != 19, k)):
    old = pg.load(args.prior, key)
    data = pd.calculate(args.directory, args.parts, key, 2, radius=pg.RADIUS, crop_stop=RIGHT_EDGE)
    save(args.out, key, data)
    np.testing.assert_array_equal(load(args.out, key), data)
    print(key, data.shape, int(np.count_nonzero(old != data)), flush=True)


if __name__ == "__main__":
  main()
