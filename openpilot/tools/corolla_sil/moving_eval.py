"""Offline warning coverage on moving KITTI cameras. This experiment issues no control commands."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openpilot.tools.corolla_sil import kitti_band, kitti_labels, kitti_motion, kitti_moving, kitti_regionlets
from openpilot.tools.corolla_sil.kitti_occupancy import in_band
from openpilot.tools.corolla_sil.kitti_tracks import FPS, track_detections
from openpilot.tools.corolla_sil.moving_events import extend, summarize
from openpilot.tools.corolla_sil.moving_projection import Prediction, anticipate, points, predictions
from openpilot.tools.corolla_sil.video_eval import associate
from openpilot.tools.corolla_sil.video_tracker import Tracker

if TYPE_CHECKING:
  from openpilot.tools.corolla_sil.kitti_band import Band
  from openpilot.tools.corolla_sil.kitti_labels import Sequence
  from openpilot.tools.corolla_sil.kitti_motion import Motion

HOLDS = (0, 3, 12)


def reference(seq: Sequence, raw: np.ndarray) -> list[np.ndarray]:
  """Only high-score proposals. Regionlets scores are uncalibrated and have no probability interpretation."""
  return track_detections(Tracker("greedy", FPS), raw[raw[:, 5] >= 1.], seq.frames)


def owners(seq: Sequence, obs: list[np.ndarray]) -> np.ndarray:
  """Scoring only. Identify the person matched to each box at capture time, -1 if unmatched."""
  if len(obs) != seq.frames:
    raise ValueError("Incomplete detections")
  gt = seq.people
  indices = np.searchsorted(gt[:, 0], np.arange(seq.frames + 1))
  result = []
  for t, boxes in enumerate(obs):
    people = gt[indices[t]:indices[t + 1]]
    match = associate(boxes[:, 1:5], boxes[:, 5], np.arange(1, len(boxes) + 1), people[:, 2:6])
    assigned = np.full(len(boxes), -1)
    assigned[match[match > 0] - 1] = people[match > 0, 1].astype(int)
    result.append(assigned)
  return np.concatenate(result)


def identity(seq: Sequence, pred: Prediction, owner: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
  """Current label by capture-time identity. No target-frame rematching to a different person."""
  gt = seq.people
  in_path = in_band(gt[:, [6, 8]])
  by_id = {(int(t), int(pid)): i for i, (t, pid) in enumerate(gt[:, :2])}
  captured = owner[pred.index]
  index = np.array([by_id.get((t, pid), -1) for t, pid in zip(pred.frame, captured, strict=True)], dtype=int)
  alive = index >= 0
  mapped = index[alive]
  if len(np.unique(mapped)) != len(mapped):
    raise ValueError("A current person cannot receive multiple credits")
  hits = np.zeros(len(gt), dtype=bool)
  hits[mapped] = pred.selected[alive]
  expected = np.bincount(gt[in_path, 0].astype(int), minlength=seq.frames)
  found = np.bincount(gt[hits & in_path, 0].astype(int), minlength=seq.frames)
  warned = np.bincount(pred.frame[pred.selected], minlength=seq.frames) > 0
  if np.any((found > expected) | ((found > 0) & ~warned)):
    raise ValueError("Impossible coverage")
  errors = np.abs(gt[mapped][:, [6, 8]] - pred.xz[alive])
  inside = in_path[mapped]
  return {
    "labels": len(gt), "available": len(pred.index), "matched": int((captured >= 0).sum()), "alive": len(mapped),
    "person_frames": int(in_path.sum()), "matched_current_people": int(inside.sum()), "covered_people": int(found.sum()),
    "all_covered": int(((found > 0) & (found == expected)).sum()),
    "wrong_only": int((warned & (expected > 0) & (found == 0)).sum()),
    "sum_abs_x_m": float(errors[:, 0].sum()), "sum_abs_z_m": float(errors[:, 1].sum()),
    "inside_abs_x_m": float(errors[inside, 0].sum()), "inside_abs_z_m": float(errors[inside, 1].sum()),
  }, warned, found


def _context(active: np.ndarray, motion: Motion, band: Band) -> dict:
  extra = active & ~band.people
  missed = ~active & band.people
  releases = np.r_[False, active[:-1] & ~active[1:]]
  return {
    "extra_unannotated": int((extra & ~band.annotated).sum()),
    "extra_other": int((extra & band.other).sum()),
    "extra_wider": int((extra & band.wider).sum()),
    "extra_near": int((extra & band.near).sum()),
    "extra_outside": int((extra & ~(band.wider | band.near)).sum()),
    "releases_wider": int((releases & band.wider).sum()),
    "high_posacc_occupied": int(((motion.posacc > 1.) & band.people).sum()),
    "high_posacc_missed": int(((motion.posacc > 1.) & missed).sum()),
  }


def evaluate(key: int, source: str, seq: Sequence, motion: Motion, band: Band, obs: list[np.ndarray] | None, *, early=False):
  if (len(motion.speed) != seq.frames or len(band.people) != seq.frames or (source == "labels") != (obs is None)):
    raise ValueError("Unexpected timeline or diagnostic arm")
  if obs is None:
    measurements = seq.people[:, [0, 1, 6, 7, 8]].copy()
    measurements[:, 1] += 1
  else:
    measurements = points(seq.p2, obs)
  forecasts = predictions(measurements, motion)
  if early:
    forecasts = anticipate(forecasts)
  # No ground-truth association is fed back to the predictor.
  owner = seq.people[:, 1].astype(int) if obs is None else owners(seq, obs)
  counts, policies, events = [], [], []
  for pred in forecasts:
    name = {"seq": key, "source": source, "method": pred.method}
    row, alert, found = identity(seq, pred, owner)
    if obs is None and pred.method == "now" and not np.array_equal(alert, band.people):
      raise ValueError("Disagreement between truth and independent band parser")
    counts.append({**name, **row})
    for hold in HOLDS:
      summary, runs = summarize(band.people, alert, motion.speed, hold)
      active = extend(alert, hold)
      policies.append({**name, **summary, **_context(active, motion, band)})
      for event in runs:
        section = slice(event["start"], event["end"] + 1)
        events.append({
          **name, "hold": hold, **event,
          "entry_mps": float(motion.speed[event["start"]]), "min_mps": float(motion.speed[section].min()),
          "direct_correct": int((found[section] > 0).sum()),
          "held_only": int((active[section] & ~alert[section]).sum()),
        })
  return counts, policies, events


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--source", choices=("public", "square", "faster"), default="public")
  parser.add_argument("--cache", type=Path)
  parser.add_argument("--anticipate", action="store_true")
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  public = args.source == "public"
  if not public and args.cache is None:
    parser.error("Image inference requires --cache")
  data = kitti_labels.load(args.directory)
  keys = tuple(data) if public else tuple(kitti_moving.SAMPLES)
  motion = kitti_motion.load(args.directory, keys=keys)
  band = kitti_band.load(args.directory)
  raw = kitti_regionlets.load(args.directory) if public else {}
  tables = {"counts": [], "policies": [], "events": []}
  for key in keys:
    seq = data[key]
    if public:
      arms = [("labels", None), ("regionlets", reference(seq, raw[key]))]
    else:
      arms = [(args.source, kitti_moving.track(args.cache, key, args.source))]
    for source, obs in arms:
      for table, rows in zip(tables.values(), evaluate(key, source, seq, motion[key], band[key], obs, early=args.anticipate), strict=True):
        table.extend(rows)
  args.out.mkdir(parents=True, exist_ok=True)
  prefix = "early" if args.anticipate else "moving"
  for name, rows in tables.items():
    path = args.out / f"{prefix}_{args.source}_{name}.csv"
    with path.open("w", newline="") as f:
      writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
      writer.writeheader()
      for row in rows:
        writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    print(path.name, len(rows))


if __name__ == "__main__":
  main()
