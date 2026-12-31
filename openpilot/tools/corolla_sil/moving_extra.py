"""Retrospective context for unheld Regionlets alerts outside the current pedestrian band.

Only part_* columns partition extra frames. All extra_* context counts can overlap.
Future occupancy is not an identity match and does not prove that an alert was justified.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_band, kitti_labels, kitti_motion, kitti_regionlets
from openpilot.tools.corolla_sil.moving_eval import reference
from openpilot.tools.corolla_sil.moving_projection import anticipate, points, predictions

METHODS = ("stale", "integrated", "trend", "either", "far", "cross")
HORIZON = 15  # frames, nominally 1.5 s


def classify(active: np.ndarray, band: kitti_band.Band, boxes: np.ndarray) -> dict[str, int]:
  """Use the next and previous 15 frames, excluding the current frame, within a single clip."""
  people = band.people
  n = len(people)
  if (not n or active.shape != (n,) or active.dtype.kind != "b" or boxes.shape != (n,) or boxes.dtype.kind not in "iu" or
      np.any(boxes < 0) or np.any(people & (boxes == 0)) or np.any((boxes > 0) & ~band.annotated)):
    raise ValueError("Expected aligned alerts, band occupancy and pedestrian label counts")
  t = np.arange(n)
  cumulative = np.r_[0, np.cumsum(people)]
  future = cumulative[np.minimum(t + HORIZON + 1, n)] > cumulative[t + 1]
  recent = cumulative[t] > cumulative[np.maximum(t - HORIZON, 0)]
  extra = active & ~people
  remaining = extra.copy()
  parts = {}
  # Positive evidence in the available suffix takes priority over right censoring.
  for name, mask in (("future_15", future), ("censored", t + HORIZON >= n), ("unannotated", ~band.annotated),
                     ("other", band.other), ("wider", band.wider), ("near", band.near)):
    parts[f"part_{name}"] = int((remaining & mask).sum())
    remaining &= ~mask
  return {
    "frames": n, "labels": int(boxes.sum()), "occupied": int(people.sum()), "active": int(active.sum()), "extra": int(extra.sum()),
    **parts, "part_rest": int(remaining.sum()),
    "extra_recent_15": int((extra & recent).sum()), "extra_any_pedestrian": int((extra & (boxes > 0)).sum()),
    "extra_recent_and_pedestrian": int((extra & recent & (boxes > 0)).sum()),
    "extra_unannotated": int((extra & ~band.annotated).sum()), "extra_other": int((extra & band.other).sum()),
    "extra_wider": int((extra & band.wider).sum()), "extra_near": int((extra & band.near).sum()),
    "extra_outside": int((extra & ~(band.wider | band.near)).sum()),
  }


def evaluate(directory: Path) -> list[dict]:
  data = kitti_labels.load(directory)
  motion = kitti_motion.load(directory, keys=data)
  bands = kitti_band.load(directory)
  raw = kitti_regionlets.load(directory)
  rows = []
  for key, seq in data.items():
    # Match moving_eval's >= 1.0 score, greedy tracking and zero hold. No labels enter forecasting.
    forecasts = predictions(points(seq.p2, reference(seq, raw[key])), motion[key])
    by_method = {p.method: p for p in forecasts + anticipate(forecasts)}
    boxes = np.bincount(seq.people[:, 0].astype(int), minlength=seq.frames)
    for method in METHODS:
      pred = by_method[method]
      active = np.bincount(pred.frame[pred.selected], minlength=seq.frames) > 0
      counts = classify(active, bands[key], boxes)
      rows.append({"seq": key, "source": "regionlets", "method": method, "hold": 0, **counts})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  rows = evaluate(args.directory)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
