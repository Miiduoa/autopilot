"""Audit spatial overlaps of unmatched KITTI person outputs. No official ignore or false-alarm labels."""
import argparse
import csv
import io
from pathlib import Path
import zipfile

import numpy as np

from openpilot.tools.corolla_sil.kitti_detect import SAMPLES, cached
from openpilot.tools.corolla_sil.kitti_labels import LABELS_SHA
from openpilot.tools.corolla_sil.pedestrian_eval import verified
from openpilot.tools.corolla_sil.video_eval import associate
from openpilot.tools.corolla_sil.video_tracker import iou_matrix


def classify(boxes: np.ndarray, scores: np.ndarray, kinds: np.ndarray, labels: np.ndarray) -> dict:
  """Partition unmatched outputs by overlap. Priority order makes counts mutually exclusive."""
  people = labels[kinds == "Pedestrian"]
  ids = associate(boxes, scores, np.arange(1, len(boxes) + 1), people)
  mask = np.ones(len(boxes), dtype=bool)
  mask[ids[ids > 0] - 1] = False
  unmatched = boxes[mask]
  overlap = iou_matrix(unmatched, people).max(axis=1, initial=0.)
  ignored = labels[kinds == "DontCare"]
  sizes = np.minimum(unmatched[:, None, 2:], ignored[:, 2:]) - np.maximum(unmatched[:, None, :2], ignored[:, :2])
  area = np.prod(unmatched[:, 2:] - unmatched[:, :2], axis=1)
  covered = (np.prod(np.maximum(sizes, 0.), axis=2) >= .5 * area[:, None]).any(axis=1)
  buckets = {
    "duplicate": overlap >= .5,
    "partial": overlap >= .1,
    "person": (iou_matrix(unmatched, labels[kinds == "Person"]) >= .5).any(axis=1),
    "cyclist": (iou_matrix(unmatched, labels[kinds == "Cyclist"]) >= .5).any(axis=1),
    "ignored": covered,
  }
  counts = {"outputs": len(boxes), "unmatched": len(unmatched)}
  remaining = np.ones(len(unmatched), dtype=bool)
  for category, criterion in buckets.items():
    counts[category] = int((remaining & criterion).sum())
    remaining &= ~criterion
  counts["other"] = int(remaining.sum())
  return counts


def audit(directory: Path, cache: Path) -> list[dict]:
  rows = []
  with zipfile.ZipFile(io.BytesIO(verified(directory / "data_tracking_label_2.zip", LABELS_SHA))) as archive:
    for key, sample in SAMPLES.items():
      lines = [line.split() for line in archive.read(f"training/label_02/{key:04d}.txt").decode("ascii").splitlines()]
      lines.sort(key=lambda row: (int(row[0]), int(row[1])))
      frames = np.array([int(row[0]) for row in lines])
      boxes = np.array([row[6:10] for row in lines], dtype=float)
      kinds = np.array([row[2] for row in lines])
      for source in ("full", "small", "square", "faster"):
        raw = cached(cache, key, source)
        for threshold in (.5, .25):
          total = {}
          for frame in sample.frames:
            pred = raw[(raw[:, 0] == frame) & (raw[:, 5] >= threshold)]
            current = frames == frame
            stats = classify(pred[:, 1:5], pred[:, 5], kinds[current], boxes[current])
            for name, value in stats.items():
              total[name] = total.get(name, 0) + value
          rows.append({"seq": key, "source": source, "threshold": threshold, **total})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("cache", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  rows = audit(args.directory, args.cache)
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
