"""Offline MOT17 full-frame timing sanity check. No tracking or retiming.

For each retained frame i, compare the same detections to annotations at
i + label_offset_s * fps. A positive offset uses later labels. A static
scene can match under multiple offsets; this cannot certify frame sync.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.video_detect import CLIPS, Clip
from openpilot.tools.corolla_sil.video_eval import associate, detections
from openpilot.tools.corolla_sil.video_labels import load
from openpilot.tools.corolla_sil.video_tracker import HIGH

OFFSETS = (-1, 0, 1)


def score(truth: dict[int, np.ndarray], observations: list[np.ndarray], clip: Clip) -> list[dict]:
  """Use one common one-based detection window and count each label window separately."""
  fps, n = clip.fps, clip.count
  if fps <= 0 or n <= 2 * fps:
    raise ValueError("Need more than two seconds of video at a positive frame rate")
  if len(observations) != n or set(truth) != set(range(1, n + 1)):
    raise ValueError("Inconsistent video timeline")

  first, last = fps + 1, n - fps
  outputs = 0
  labels = dict.fromkeys(OFFSETS, 0)
  matches = dict.fromkeys(OFFSETS, 0)
  for i in range(first, last + 1):
    raw = observations[i - 1]
    obs = raw[raw[:, 4] >= HIGH]
    outputs += len(obs)
    # Frame-local positive IDs let associate count each box at most once.
    ids = np.arange(1, len(obs) + 1)
    for offset in OFFSETS:
      gt = truth[i + offset * fps]
      labels[offset] += len(gt)
      assigned = associate(obs[:, :4], obs[:, 4], ids, gt[:, 1:5])
      matches[offset] += int(np.count_nonzero(assigned > 0))
  return [{
    "fps": fps, "frames": last - first + 1, "label_offset_s": offset,
    "first_detection_frame": first, "last_detection_frame": last,
    "first_label_frame": first + offset * fps, "last_label_frame": last + offset * fps,
    "detections": outputs, "labels": labels[offset], "matches": matches[offset],
  } for offset in OFFSETS]


def evaluate(archive: Path, cache: Path, key: str) -> list[dict]:
  metrics = score(load(archive, key), detections(cache, key, "full"), CLIPS[key])
  return [{"clip": f"MOT17-{key}", "mode": "full", **row} for row in metrics]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("cache", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  rows = [row for key in CLIPS for row in evaluate(args.archive, args.cache, key)]
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
