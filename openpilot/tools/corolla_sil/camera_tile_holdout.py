"""Frozen single-frame contrast checks on additional KITTI Tracking clips 0016 and 0017.

Both configurations share the left narrow projection. The wide projection is
either from that camera (left) or from the rectified right camera (stereo).
These are paired observations, not independent samples or C3X measurements.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_tiles
from openpilot.tools.corolla_sil.camera_stereo import SHAPE, load
from openpilot.tools.corolla_sil.road_eval import write

ONSETS = {16: (30, 90, 150), 17: (30, 75, 120)}
PAIRS = {"left": 1, "stereo": 2}


def broad(row: dict) -> bool:
  """Frozen after 0015/0019: at least eight overlapping 64 px squares on the same view."""
  return max(int(row["narrow64"]), int(row["wide64"])) >= 8


def evaluate(key: int, images: np.ndarray, onsets: tuple[int, ...]) -> list[dict]:
  if images.ndim != 5 or images.shape[1:] != SHAPE or images.dtype != np.uint8:
    raise ValueError("Expected three packed views per frame")
  rows = []
  for pair, wide in PAIRS.items():
    # Match the same source frames and random seeds for each configuration.
    views = images[:, :wide + 1:wide]
    for r in camera_tiles.evaluate(key, views, len(images), onsets):
      rows.append({"pair": pair, **r, "broad": broad(r)})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("cache", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected a .csv output")
  rows = []
  for key, onsets in ONSETS.items():
    rows.extend(evaluate(key, load(args.cache, key), onsets))
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)
  print(len(rows), "paired checks")


if __name__ == "__main__":
  main()
