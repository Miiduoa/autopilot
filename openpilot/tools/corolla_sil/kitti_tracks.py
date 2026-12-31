"""Offline anonymous KITTI tracks and local diagnostics for two complete 10 Hz sequences.

Assignments use only present and past detections. Ground truth enters only when
scoring. Unmatched outputs include duplicates, ignored regions and annotation gaps.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import groupby, pairwise, product
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openpilot.tools.corolla_sil.kitti_detect import SAMPLES, cached
from openpilot.tools.corolla_sil.video_tracker import HIGH, LOW, METHODS, Tracker

if TYPE_CHECKING:
  from openpilot.tools.corolla_sil.kitti_labels import Sequence

FRAMES = {16: 209, 17: 145}
SOURCES = ("square", "faster")
FPS = 10


def track(cache: Path, key: int, source: str, method: str) -> list[np.ndarray]:
  """List indexed by zero-based KITTI frame. Return float [track_id, x0, y0, x1, y1, score].

  Every frame advances the tracker. Only observations assigned a positive ID
  are emitted, in original detection order, with no boxes filled in on misses.
  """
  if key not in FRAMES or source not in SOURCES or SAMPLES[key].frames != tuple(range(FRAMES[key])):
    raise ValueError("Expected a complete KITTI 0016 or 0017 sequence and a supported source")
  return track_detections(Tracker(method, FPS), cached(cache, key, source), FRAMES[key])


def track_detections(tracker: Tracker, detections: np.ndarray, count: int) -> list[np.ndarray]:
  """Apply a fresh tracker to a validated zero-based cache, including every empty frame."""
  indices = np.searchsorted(detections[:, 0], np.arange(count + 1))
  result = []
  for frame, (start, end) in enumerate(pairwise(indices), 1):
    obs = detections[start:end, 1:]
    ids = tracker.update(frame, obs[:, :4], obs[:, 4])
    result.append(np.column_stack((ids, obs))[ids > 0].astype(float, copy=False))
  return result


def _lengths(prefix: str, lengths: list[int]) -> dict[str, int]:
  """Disjoint bins measured in emitted or annotated frames, excluding gaps."""
  return {
    prefix: len(lengths), f"{prefix}_frames": sum(lengths), f"{prefix}_max_frames": max(lengths, default=0),
    f"{prefix}_1": lengths.count(1), f"{prefix}_2to4": sum(2 <= n <= 4 for n in lengths),
    f"{prefix}_5to9": sum(5 <= n <= 9 for n in lengths), f"{prefix}_ge10": sum(n >= 10 for n in lengths),
  }


def _continuity(frames: dict[int, list[int]], owner: dict[int, int], histories: dict[int, list[int]]) -> dict[str, int]:
  """Count internal miss runs and ID changes between successive hits on each person.

  The longest miss includes leading, trailing and entirely missed trajectories.
  A stable run requires the same positive ID on consecutive annotated frames.
  """
  gaps, stable, misses, unseen = [], [], [], []
  switches = adjacent = 0
  for ids in histories.values():
    hits = [i for i, value in enumerate(ids) if value > 0]
    if not hits:
      unseen.append(len(ids))
    for i, j in pairwise(hits):
      if j > i + 1:
        gaps.append(j - i - 1)
      if ids[i] != ids[j]:
        switches += 1
        adjacent += int(j == i + 1)
    runs = [(value, len(list(group))) for value, group in groupby(ids)]
    stable.append(max((n for value, n in runs if value > 0), default=0))
    misses.extend(n for value, n in runs if value < 0)

  orphan = [ticks for tid, ticks in frames.items() if tid not in owner]
  # Equal frame-minus-index values identify consecutive emissions despite tracker gaps.
  consecutive = [max(len(list(g)) for _, g in groupby(enumerate(ticks), key=lambda pair: pair[1] - pair[0])) for ticks in orphan]
  return {
    "targets": len(histories), "tracks": len(frames), "fragmentations": len(gaps),
    "fragmentations_ge5": sum(g >= 5 for g in gaps), "longest_internal_gap": max(gaps, default=0),
    "longest_miss": max(misses, default=0), "switches": switches, "adjacent_switches": adjacent,
    "stable_ge5": sum(n >= 5 for n in stable), "stable_ge10": sum(n >= 10 for n in stable),
    **_lengths("never_seen", unseen), **_lengths("never_matched_tracks", [len(ticks) for ticks in orphan]),
    "never_matched_run_ge5": sum(n >= 5 for n in consecutive), "never_matched_max_run": max(consecutive, default=0),
  }


def score(seq: Sequence, observations: list[np.ndarray]) -> dict[str, int]:
  """One-to-one IoU matches at 0.50. A handoff is a change of person for one predicted ID, even across gaps."""
  from openpilot.tools.corolla_sil.kitti_range import breakdown
  from openpilot.tools.corolla_sil.video_eval import associate

  if len(observations) != seq.frames:
    raise ValueError("Incomplete observation timeline")
  gt = seq.people
  matched = np.zeros(len(gt), dtype=bool)
  histories: dict[int, list[int]] = defaultdict(list)
  last: dict[int, int] = {}
  frames: dict[int, list[int]] = defaultdict(list)
  owner: dict[int, int] = {}
  outputs = handoffs = low_outputs = low_hits = 0
  offsets = np.searchsorted(gt[:, 0], np.arange(seq.frames + 1))
  for t, obs in enumerate(observations):
    if obs.ndim != 2 or obs.shape[1] != 6 or not np.isfinite(obs).all():
      raise ValueError("Malformed observations")
    ids, boxes, scores = obs[:, 0], obs[:, 1:5], obs[:, 5]
    if (np.any((ids <= 0) | (ids != np.floor(ids))) or len(np.unique(ids)) != len(ids) or
        np.any((scores < LOW) | (scores > 1.)) or np.any(boxes[:, 2:] <= boxes[:, :2])):
      raise ValueError("Invalid or duplicate track observation")
    for identity in ids:
      frames[int(identity)].append(t)
    a, b = offsets[t:t + 2]
    people = gt[a:b]
    assigned = associate(boxes, scores, ids.astype(int), people[:, 2:6])
    matched[a:b] = assigned > 0
    outputs += len(obs)
    low_outputs += int(np.sum(scores < HIGH))
    low_hits += int(np.isin(assigned, ids[scores < HIGH]).sum())
    for pid, tid in zip(people[:, 1].astype(int).tolist(), assigned.tolist(), strict=True):
      if pid in last and last[pid] + 1 != t:
        raise ValueError("Gapped or duplicate pedestrian labels")
      last[pid] = t
      histories[pid].append(tid)
      if tid > 0:
        handoffs += int(tid in owner and owner[tid] != pid)
        owner[tid] = pid

  hits = int(matched.sum())
  result = {
    "frames": seq.frames, "labels": len(gt), "outputs": outputs, "hits": hits, "misses": len(gt) - hits, "unmatched": outputs - hits,
    "low_outputs": low_outputs, "low_hits": low_hits, "handoffs": handoffs, **_continuity(frames, owner, histories),
  }
  for name, mask in breakdown(gt).items():
    if name != "all":
      result[name + "_labels"] = int(mask.sum())
      result[name + "_hits"] = int(matched[mask].sum())
  return result


def main() -> None:
  from openpilot.tools.corolla_sil.kitti_labels import load

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path, help="KITTI label and calibration archives")
  parser.add_argument("cache", type=Path, help="Verified square and Faster R-CNN detection caches")
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  truth = load(args.directory)
  rows = []
  for key, source, method in product(FRAMES, SOURCES, METHODS):
    observations = track(args.cache, key, source, method)
    rows.append({"seq": key, "source": source, "method": method, **score(truth[key], observations)})
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
