"""Offline camera-frame band occupancy on KITTI 0016 and 0017.

Every accepted anonymous box participates in the warning. Only scoring uses
labels. A band is a fixed region of camera coordinates, with no vehicle path,
motion compensation, braking policy or inference about right of way.
"""
import argparse
import csv
import io
from itertools import product
from pathlib import Path
import zipfile

import numpy as np

from openpilot.tools.corolla_sil.kitti_detect import SAMPLES
from openpilot.tools.corolla_sil.kitti_labels import LABELS_SHA, Sequence, load
from openpilot.tools.corolla_sil.kitti_range import locate
from openpilot.tools.corolla_sil.kitti_tracks import FPS, FRAMES, SOURCES, track
from openpilot.tools.corolla_sil.pedestrian_eval import verified
from openpilot.tools.corolla_sil.video_eval import associate
from openpilot.tools.corolla_sil.video_tracker import METHODS

LATENCY_MS = 150
LAG = (LATENCY_MS * FPS + 999) // 1000  # latest available capture at each 10 Hz scoring instant


def in_band(xz: np.ndarray) -> np.ndarray:
  x, z = xz.T
  return (np.abs(x) <= 1.20) & (z > 0.) & (z <= 20.)


def context(text: str, frames: int) -> np.ndarray:
  """Per-frame presence in the band of cyclists and all other non-pedestrian classes."""
  present = np.zeros((frames, 2), dtype=bool)
  for line in text.splitlines():
    fields = line.split()
    if len(fields) != 17:
      raise ValueError("Expected KITTI tracking labels")
    kind = fields[2]
    if kind in ("DontCare", "Pedestrian"):
      continue
    t = int(fields[0])
    xz = np.array([[fields[13], fields[15]]], dtype=float)
    if not 0 <= t < frames or not np.isfinite(xz).all():
      raise ValueError("Invalid context label")
    if in_band(xz)[0]:
      present[t, int(kind != "Cyclist")] = True
  return present


def _matches(obs: np.ndarray, candidates: np.ndarray, gt: np.ndarray) -> dict[int, int]:
  """Map GT person to detection row, associating the entire frame before checking the band."""
  ids = associate(obs[:, 1:5], obs[:, 5], np.arange(1, len(obs) + 1), gt[:, 2:6])
  return {int(gt[i, 1]): int(ids[i] - 1) for i in np.flatnonzero(ids > 0) if candidates[ids[i] - 1]}


def score(seq: Sequence, obs: list[np.ndarray], others: np.ndarray, height: int) -> dict[str, int]:
  """Compare synchronous and delayed warnings against all concurrent GT frames.

  Delayed IoU uses the last delivered boxes as-is against *current* image boxes.
  Also report how many current person-frames have a matching identity at capture,
  avoiding credit for an old box now overlapping a different pedestrian.
  """
  n = seq.frames
  if len(obs) != n or others.shape != (n, 2) or height <= 0:
    raise ValueError("Inconsistent occupancy timeline or image height")
  # No matching, visibility or category information enters these decisions.
  selected = [in_band(locate(seq.p2, rows[:, 1:5], 1.70, "fixed")) for rows in obs]
  warnings = [bool(mask.any()) for mask in selected]
  truth = np.split(seq.people, np.searchsorted(seq.people[:, 0], np.arange(1, n)))
  source_matches = [_matches(rows, mask, gt) for rows, mask, gt in zip(obs, selected, truth, strict=True)]
  people = [{int(row[1]) for row in gt[in_band(gt[:, [6, 8]])]} for gt in truth]
  # Touching the last pixel row is a proxy for possible bottom cropping.
  bottom = [{int(row[1]) for row in gt if row[5] >= height - 1 and int(row[1]) in ids} for gt, ids in zip(truth, people, strict=True)]
  result = {
    "frames": n, "occupied_frames": sum(map(bool, people)), "person_frames": sum(map(len, people)),
    "people": len(set().union(*people)), "bottom_person_frames": sum(map(len, bottom)),
    "latency_ms": LATENCY_MS, "lag_frames": LAG,
  }
  for prefix, lag in (("", 0), ("delayed_", LAG)):
    covered = []
    warned, extra = [], []
    no_source_match = id_coverage = same_box_and_id = 0
    for t, ids in enumerate(people):
      i = t - lag
      # Keep the first two frames in the denominator and never wrap to the last capture.
      active = i >= 0 and warnings[i]
      warned.append(active)
      extra.append(active and not ids)
      if not active:
        covered.append(set())
        continue
      original = source_matches[i]
      now = original if not lag else _matches(obs[i], selected[i], truth[t])
      hit = ids.intersection(now)
      covered.append(hit)
      no_source_match += int(not original)
      id_coverage += len(ids.intersection(original))
      same_box_and_id += sum(original.get(pid) == now[pid] for pid in hit)

    correct = sum(map(bool, covered))
    extra_mask = np.array(extra, dtype=bool)
    warned_occupied = sum(warned) - sum(extra)
    metrics = {
      "warning_frames": sum(warned), "warned_occupied_frames": warned_occupied,
      "missed_frames": result["occupied_frames"] - warned_occupied,
      "correct_frames": correct, "wrong_only_frames": warned_occupied - correct,
      "all_covered_frames": sum(bool(ids) and hits == ids for ids, hits in zip(people, covered, strict=True)),
      "covered_person_frames": sum(map(len, covered)), "covered_people": len(set().union(*covered)),
      "bottom_covered": sum(len(ids & hits) for ids, hits in zip(bottom, covered, strict=True)),
      "extra_frames": sum(extra), "extra_cyclist": int(others[extra_mask, 0].sum()),
      "extra_other": int(others[extra_mask, 1].sum()), "extra_any_typed": int(others[extra_mask].any(axis=1).sum()),
      "no_source_match_frames": no_source_match,
    }
    if lag:
      metrics.update(source_id_person_frames=id_coverage, same_box_id_person_frames=same_box_and_id)
    result.update({prefix + k: v for k, v in metrics.items()})
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path, help="KITTI label and calibration archives")
  parser.add_argument("cache", type=Path, help="Square and Faster R-CNN detection caches")
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  truth = load(args.directory)
  data = verified(args.directory / "data_tracking_label_2.zip", LABELS_SHA)
  with zipfile.ZipFile(io.BytesIO(data)) as archive:
    others = {key: context(archive.read(f"training/label_02/{key:04d}.txt").decode("ascii"), n) for key, n in FRAMES.items()}
  rows = []
  for key, source, method in product(FRAMES, SOURCES, METHODS):
    observations = track(args.cache, key, source, method)
    metrics = score(truth[key], observations, others[key], SAMPLES[key].height)
    rows.append({"seq": key, "source": source, "method": method, **metrics})
  args.csv.parent.mkdir(exist_ok=True, parents=True)
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
