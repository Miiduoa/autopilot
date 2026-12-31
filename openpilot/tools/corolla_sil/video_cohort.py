"""Quantify selection and downsampling in the binary mask experiment."""
import argparse
import csv
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.video_eval import MODES, History, evaluate
from openpilot.tools.corolla_sil.video_labels import load
from openpilot.tools.corolla_sil.video_masks import FPS, KEY, SAMPLES, SECONDS, sample_mask
from openpilot.tools.corolla_sil.yielding import FRAME


def split(truth: dict[int, np.ndarray], logs: dict[int, History]) -> list[dict]:
  # Keep first eight seconds, remainder and short tracks disjoint.
  n = SECONDS * FPS
  groups: dict[str, list[tuple[float, float, bool]]] = {"first_8s": [], "later": [], "short": [], "sampled": []}
  sampled = {i * FRAME * FPS // 1000 for i in range(SAMPLES)}
  for t, boxes in truth.items():
    for person, _, y, _, bottom, vis in boxes:
      log = logs[int(person)]
      index = t - log.first
      if not 0 <= index < len(log.ids):
        raise ValueError("History and labels disagree")
      bucket = "short" if len(log.ids) < n else "first_8s" if index < n else "later"
      measure = (bottom - y, vis, log.ids[index] > 0)
      groups[bucket].append(measure)
      if bucket == "first_8s" and index in sampled:
        groups["sampled"].append(measure)
  if sum(row[2] for row in groups["sampled"]) != sum(sum(sample_mask(log)) for log in logs.values() if len(log.ids) >= n):
    raise RuntimeError("Sampled matches disagree with transferred schedule")
  rows = []
  for name, group in groups.items():
    if not group:
      continue
    height, visibility, matched = np.array(group).T
    rows.append({"slice": name, "labels": len(group), "matches": int(matched.sum()),
                 "median_height_px": round(float(np.median(height)), 2), "below_50px": int(np.sum(height < 50.)),
                 "low_visibility": int(np.sum(visibility < .5)), "vis90": int(np.sum(visibility >= .9))})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("cache", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  truth = load(args.archive, KEY)
  with args.csv.open("w", newline="") as f:
    writer = None
    for mode in MODES:
      for analysis, histories in evaluate(args.archive, args.cache, KEY, mode):
        for data in split(truth, histories):
          row = {"mode": mode, "policy": analysis["policy"], **data}
          if writer is None:
            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
          writer.writerow(row)


if __name__ == "__main__":
  main()
