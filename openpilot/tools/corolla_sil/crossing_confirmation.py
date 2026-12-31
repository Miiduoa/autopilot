"""Exploratory repeat on the same 19 Regionlets clips as crossing_other.

Each capture uses its own camera axis. The preceding proposal on a turning
camera therefore used a different axis. Confirmation precedes the 35 m test
and requires a proposal, not a delivered warning, on that preceding frame.
The original gate is never suppressed. There is no control simulation here.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast, crossing_other, kitti_labels, kitti_motion, kitti_regionlets
from openpilot.tools.corolla_sil.moving_eval import owners, reference
from openpilot.tools.corolla_sil.moving_projection import points
from openpilot.tools.corolla_sil.road_eval import write

REFERENCE = Path(__file__).resolve().parents[3] / "docs/altis/research/crossing_other.csv"


def masks(captures: np.ndarray, motion: kitti_motion.Motion) -> dict[str, np.ndarray]:
  """Cross-check the live history rule with direct lookup by previous frame and anonymous ID."""
  pred = crossing_forecast.forecast(captures, motion)
  confirmed = crossing_forecast.confirmed(captures, pred)
  if not np.array_equal(pred.original, crossing_other.original(captures, motion)):
    raise ValueError("Unexpected original projection")
  keys = captures[:, :2].astype(int)
  proposed = {tuple(row) for row in keys[pred.proposed]}
  prior = np.array([(t - 1, uid) in proposed for t, uid in keys], dtype=bool)
  if not np.array_equal(confirmed, pred.original | (pred.proposed & prior)):
    raise ValueError("Inconsistent consecutive support")
  return {"original": pred.original, "proposed": pred.proposed, "confirmed": confirmed}


def evaluate(key: int, seq: kitti_labels.Sequence, motion: kitti_motion.Motion, raw: np.ndarray) -> list[dict]:
  if key not in crossing_other.KEYS:
    raise ValueError("Expected a clip in the 19-clip comparison")
  obs = reference(seq, raw)
  captures = points(seq.p2, obs)
  plans = masks(captures, motion)
  owner = owners(seq, obs)
  entry = crossing_other.first_inside(seq, motion)
  later = crossing_other.first_inside(seq, motion, crossing_other.EXTENDED)
  rows = []
  for name, current in plans.items():
    # Exclusive counts always mean additions to the original 1.7 s test.
    metrics = crossing_other.score(seq, captures, owner, entry, later, current, plans["original"])
    rows.append({"seq": key, "method": name, "raw": len(raw), **metrics})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == REFERENCE.resolve():
    parser.error("Expected a separate CSV output")
  data = kitti_labels.load(args.directory)
  motion = kitti_motion.load(args.directory, keys=crossing_other.KEYS)
  raw = kitti_regionlets.load(args.directory)
  rows = [r for key in crossing_other.KEYS for r in evaluate(key, data[key], motion[key], raw[key])]
  with REFERENCE.open(newline="") as f:
    previous = (r for r in rows if r["method"] != "confirmed")
    for row, saved in zip(previous, csv.DictReader(f), strict=True):
      if {k: str(v) for k, v in row.items()} != saved:
        raise ValueError("Failed to reproduce the original two comparisons")
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
