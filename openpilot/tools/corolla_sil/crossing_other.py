"""Capture-time crossing diagnostics on 19 KITTI clips, excluding 0015 and 0019.

Use the straight axis fixed at each capture, with the full anonymous history
available up to that capture. No delayed delivery, controller, hold or braking.
Only scoring uses later poses and annotations. These are sampled center
occupancies in a fixed corridor, not contacts with a moving vehicle.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_regionlets
from openpilot.tools.corolla_sil.crossing_forecast import forecast
from openpilot.tools.corolla_sil.kitti_labels import Sequence
from openpilot.tools.corolla_sil.kitti_motion import Motion
from openpilot.tools.corolla_sil.moving_eval import owners, reference
from openpilot.tools.corolla_sil.moving_projection import apply, capture_ids, points, track_velocity
from openpilot.tools.corolla_sil.road_eval import write

KEYS = tuple(i for i in range(21) if i not in (15, 19))
HORIZON = 17  # 1.7 s at nominal 10 Hz, plus the capture itself
EXTENDED = 32  # secondary scoring check for 3.2 s forecasts
UNKNOWN, CLEAR = -2, -1


def first_inside(seq: Sequence, motion: Motion, horizon: int = HORIZON) -> np.ndarray:
  """First occupied offset per labeled capture. No occupancy + short track is unknown.

  A positive needs only one observed in-band center. A negative needs all
  samples from zero through horizon present and outside the band for this person. Never bridge gaps.
  """
  def inside(xyz: np.ndarray) -> np.ndarray:
    x, _, z = xyz.T
    return (np.abs(x) <= 1.20) & (z > 0.) & (z <= 35.)

  gt = seq.people
  if horizon not in (HORIZON, EXTENDED) or len(motion.speed) != seq.frames or gt.ndim != 2 or gt.shape[1] < 9 or not np.isfinite(gt).all():
    raise ValueError("Invalid label or pose timeline")
  frame, person = gt[:, :2].astype(int).T
  if (np.any(frame < 0) or np.any(frame >= seq.frames) or np.any(person < 0) or np.any(gt[:, :2] != np.floor(gt[:, :2])) or
      len(np.unique(gt[:, :2], axis=0)) != len(gt)):
    raise ValueError("Expected unique, in-range pedestrian rows")
  result = np.where(inside(gt[:, 6:9]), 0, UNKNOWN)
  order = np.lexsort((frame, person))
  inverse = np.linalg.inv(motion.integrated)
  for step in range(1, horizon + 1):
    # In sorted unique rows, exactly step indices and step frames between
    # two entries of the same ID implies uninterrupted observation.
    a, b = order[:-step], order[step:]
    valid = (person[a] == person[b]) & (frame[b] == frame[a] + step) & (result[a] == UNKNOWN)
    a, b = a[valid], b[valid]
    relative = inverse[frame[a]] @ motion.integrated[frame[b]]
    local = apply(relative, gt[b, 6:9])
    if step == horizon:
      result[a] = CLEAR
    result[a[inside(local)]] = step
  return result


def original(captures: np.ndarray, motion: Motion) -> np.ndarray:
  """Independent check of the original swept test, using each row's own capture axis."""
  frames, tracks = capture_ids(captures, len(motion.speed))
  poses = motion.integrated[frames]
  velocity = track_velocity(frames, tracks, apply(poses, captures[:, 2:]))
  vx = np.einsum("ni,ni->n", np.linalg.inv(poses)[:, 0, :3], velocity)
  x = captures[:, 2]
  end = x + 1.7 * np.clip(vx, -2.5, 2.5)
  return (np.minimum(x, end) <= 1.20) & (np.maximum(x, end) >= -1.20)


def episodes(gt: np.ndarray, positive: np.ndarray, hits: np.ndarray) -> dict:
  """Contiguous positive windows by GT identity. Fragmentations are internal runs of misses."""
  frame, person = gt[:, :2].astype(int).T
  order = np.lexsort((frame, person))
  idx = order[positive[order]]
  if not len(idx):
    return {"events": 0, "hit_events": 0, "fragmentations": 0}
  start = np.r_[True, (np.diff(person[idx]) != 0) | (np.diff(frame[idx]) != 1)]
  hit = hits[idx]
  covered = np.logical_or.reduceat(hit, np.flatnonzero(start))
  runs = hit & (start | np.r_[False, ~hit[:-1]])
  return {"events": len(covered), "hit_events": int(covered.sum()), "fragmentations": int(runs.sum() - covered.sum())}


def score(seq: Sequence, captures: np.ndarray, owner: np.ndarray, entry: np.ndarray, later: np.ndarray,
          lateral: np.ndarray, alternative: np.ndarray) -> dict:
  """Score a warning only for its own current IoU match, including GT misses in denominators.

  Exclusive means selected by this method but not the other method at the
  same capture. Extra frames lack a known positive at this capture and can
  include unannotated pedestrians. They are a proxy, not verified false alarms.
  """
  gt = seq.people
  if (owner.shape != (len(captures),) or entry.shape != (len(gt),) or later.shape != entry.shape or
      any(v.shape != owner.shape or v.dtype.kind != "b" for v in (lateral, alternative))):
    raise ValueError("Misaligned detections, annotations or decisions")
  frame = captures[:, 0].astype(int)
  label_frame = gt[:, 0].astype(int)
  index = {(int(t), int(pid)): i for i, (t, pid) in enumerate(gt[:, :2])}
  mapped = np.array([index.get((t, pid), -1) for t, pid in zip(frame, owner, strict=True)], dtype=int)
  matched = mapped >= 0
  if np.any(matched != (owner >= 0)) or len(np.unique(mapped[matched])) != matched.sum():
    raise ValueError("Expected one-to-one matches at capture time")
  depth = (captures[:, 4] > 0.) & (captures[:, 4] <= 35.)
  chosen = depth & lateral
  exclusive = chosen & ~alternative
  positive = entry >= 0
  warned = np.zeros(len(gt), dtype=bool)
  warned[mapped[matched & chosen]] = True
  hits = positive & warned
  only = mapped[matched & exclusive]

  def present(frames: np.ndarray) -> np.ndarray:
    return np.bincount(frames, minlength=seq.frames) > 0

  known = present(label_frame[positive])
  unknown = present(label_frame[entry == UNKNOWN])
  alerted = present(frame[chosen])
  correct = present(label_frame[hits])
  extra = alerted & ~known
  unique = alerted & ~present(frame[depth & alternative])
  return {
    "frames": seq.frames, "labels": len(gt), "people": len(np.unique(gt[:, 1])),
    "positive": int(positive.sum()), "future_only": int((entry > 0).sum()),
    "negative": int((entry == CLEAR).sum()), "unknown": int((entry == UNKNOWN).sum()),
    "captures": len(captures), "matched": int(matched.sum()), "matched_positive": int(positive[mapped[matched]].sum()),
    "lateral": int(lateral.sum()), "warnings": int(chosen.sum()),
    "hits": int(hits.sum()), "future_hits": int((hits & (entry > 0)).sum()), "misses": int((positive & ~hits).sum()),
    "negative_warn": int((warned & (entry == CLEAR)).sum()), "unknown_warn": int((warned & (entry == UNKNOWN)).sum()),
    "unmatched_warn": int((chosen & ~matched).sum()),
    "exclusive": int(exclusive.sum()), "exclusive_hits": int(positive[only].sum()),
    "exclusive_negative": int((entry[only] == CLEAR).sum()), "exclusive_unknown": int((entry[only] == UNKNOWN).sum()),
    "exclusive_unmatched": int((exclusive & ~matched).sum()),
    "later_only": int((later > HORIZON).sum()), "later_hits": int((warned & (later > HORIZON)).sum()),
    "extended_negative_warn": int((warned & (later == CLEAR)).sum()), "extended_unknown_warn": int((warned & (later == UNKNOWN)).sum()),
    "positive_frames": int(known.sum()), "warning_frames": int(alerted.sum()), "correct_frames": int(correct.sum()),
    "wrong_only_frames": int((alerted & known & ~correct).sum()), "extra_frames": int(extra.sum()),
    "extra_unknown_frames": int((extra & unknown).sum()), "extra_unlabeled_frames": int((extra & ~present(label_frame)).sum()),
    "exclusive_frames": int(unique.sum()), "exclusive_extra_frames": int((unique & extra).sum()),
    "warning_runs": int((alerted & np.r_[True, ~alerted[:-1]]).sum()),
    **episodes(gt, positive, hits),
  }


def evaluate(key: int, seq: Sequence, motion: Motion, raw: np.ndarray) -> list[dict]:
  if key not in KEYS:
    raise ValueError("Expected a sequence outside the two development clips")
  obs = reference(seq, raw)
  captures = points(seq.p2, obs)
  plan = forecast(captures, motion)
  if (not np.array_equal(plan.original, original(captures, motion)) or
      not np.allclose(plan.x, captures[:, 2], rtol=0., atol=1e-9) or not np.allclose(plan.z, captures[:, 4], rtol=0., atol=1e-9)):
    raise ValueError("Unexpected capture axis or original selection")
  # All predictions are frozen before assigning identities or looking ahead.
  owner = owners(seq, obs)
  entry, later = first_inside(seq, motion), first_inside(seq, motion, EXTENDED)
  result = []
  for name, current, other in (("original", plan.original, plan.proposed), ("proposed", plan.proposed, plan.original)):
    result.append({"seq": key, "method": name, "raw": len(raw), **score(seq, captures, owner, entry, later, current, other)})
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected CSV output")
  data = kitti_labels.load(args.directory)
  motion = kitti_motion.load(args.directory, keys=KEYS)
  raw = kitti_regionlets.load(args.directory)
  rows = [row for key in KEYS for row in evaluate(key, data[key], motion[key], raw[key])]
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
