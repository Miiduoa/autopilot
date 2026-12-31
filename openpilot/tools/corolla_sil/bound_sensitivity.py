"""Continuous offset slices through the changed score of run 85.

Offsets change only scoring, moving all labeled people together. At fixed
lateral offset, solve for the union of forward offsets yielding any contact;
or switch axes. Each 10 ms segment is linear under the original score model.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_owners, bound_replay, crowd_score, moving_clearance, moving_trace
from openpilot.tools.corolla_sil.moving_gate import BUMPER

LIMIT = .30
POINT = (-.25, .10)
GRID = np.arange(-300, 301, 5) / 1000.


def merge(intervals):
  """Clip to the diagnostic range, retaining isolated tangencies and separate visits."""
  result = []
  for a, b in sorted(intervals):
    left, right = max(a, -LIMIT), min(b, LIMIT)
    if left > right:
      continue
    if result and left <= result[-1][1] + 1e-10:
      result[-1] = (result[-1][0], max(right, result[-1][1]))
    else:
      result.append((left, right))
  return result


def paths(gt, front):
  """Relative lateral/longitudinal segments. Never join gaps in annotations."""
  if (gt.ndim != 2 or gt.shape[1] < 9 or not np.isfinite(gt).all() or front.ndim != 1 or not np.isfinite(front).all() or
      np.any(gt[:, :2] != np.floor(gt[:, :2])) or np.any(gt[:, :2] < 0.) or np.any(10*gt[:, 0] >= len(front))):
    raise ValueError("Expected in-window pedestrian rows and a finite 100 Hz trajectory")
  lookup = {(int(r[0]), int(r[1])): r[[6, 8]] for r in gt}
  if len(lookup) != len(gt):
    raise ValueError("Duplicate label")
  pieces = []
  for (t, pid), start in lookup.items():
    end = lookup.get((t + 1, pid))
    if end is None:
      sample = start - [0., front[t*10]]
      pieces.append(np.array([[sample, sample]]))
    else:
      points = np.linspace(start, end, 11)
      points[:, 1] -= front[t*10:t*10+11]
      pieces.append(np.stack([points[:-1], points[1:]], axis=1))
  return np.concatenate(pieces) if pieces else np.empty((0, 2, 2))


def intervals(segments: np.ndarray, axis: int, offset: float):
  """Restrict one coordinate to a slab, then project the feasible segment onto the offset of the other axis."""
  if axis not in (0, 1) or not np.isfinite(offset):
    raise ValueError("Invalid offset slice")
  low, high = crowd_score.LOW, crowd_score.HIGH
  fixed = 1-axis
  start = segments[:, 0, fixed] + offset
  delta = segments[:, 1, fixed] - segments[:, 0, fixed]
  constant = delta == 0.
  outside = constant & ((start < low[fixed] - 1e-10) | (start > high[fixed] + 1e-10))
  a = np.divide(low[fixed] - start, delta, where=~constant, out=np.full_like(start, -np.inf))
  b = np.divide(high[fixed] - start, delta, where=~constant, out=np.full_like(start, np.inf))
  u, v = np.maximum(0., np.minimum(a, b)), np.minimum(1., np.maximum(a, b))
  use = ~outside & (u <= v + 1e-10)
  p = segments[use, 0, axis]
  span = segments[use, 1, axis] - p
  x, y = p + u[use]*span, p + v[use]*span
  return merge(zip(low[axis] - np.maximum(x, y), high[axis] - np.minimum(x, y), strict=True))


def difference_length(first, second):
  """Length of the part of a union not covered by another union, without counting endpoints twice."""
  common = sum(max(0., min(b, d) - max(a, c)) for a, b in first for c, d in second)
  return max(0., sum(b-a for a, b in first) - common)


def audit(gt, result, axis, fixed):
  front = result.cols["x"] + BUMPER
  segments = paths(gt, front)
  spans = intervals(segments, axis, fixed)
  mask = []
  for pos in GRID:
    dx, dz = (pos, fixed) if axis == 0 else (fixed, pos)
    hit = crowd_score._first_contact(gt, front - dz, -dx)[0] is not None
    if hit != any(a-1e-10 <= pos <= b+1e-10 for a, b in spans):
      raise ValueError("Continuous interval disagrees with first-contact scoring")
    mask.append(int(hit))
  shifted = gt.copy()
  shifted[:, [6, 8]] += POINT
  gap = moving_clearance.closest(shifted, front)
  hit = crowd_score.score(shifted, result, -BUMPER)
  if not gap or (gap[0] == 0.) != hit["contact"] or hit["contact"] != bool(mask[list(GRID).index(POINT[axis])]):
    raise ValueError("Inconsistent point score")
  return spans, {"mask": "".join(map(str, mask)), "point_gap_m": gap[0], "point_nearest": gap[2],
                 **{"point_"+k: hit[k] for k in ("contact_id", "contact_type", "contact_s", "impact_kph")}}


def cases(directory, cache, reports):
  for inputs in bound_owners.affected_scenes(directory, cache, reports):
    if inputs[-2]["run"] != "85":
      continue
    trial, _ = bound_owners.build_trial(*inputs)
    ref = bound_replay.reference(bound_replay.Case(inputs[-1], trial, trial.saved))
    results = {"reference": ref[1]}
    for policy in ("restore", "nearest"):
      results[policy] = bound_replay.compare(trial, ref, policy)[1]
    for pose, gt in (("integrated", trial.scene.gt), ("gps", trial.scene.gps_gt)):
      for axis in (0, 1):
        fixed = POINT[1-axis]
        original = []
        for policy, result in results.items():
          spans, info = audit(gt, result, axis, fixed)
          if policy == "reference":
            original = spans
          yield {"run": 85, "mode": inputs[-1], "policy": policy, "pose": pose, "vary": ("right", "forward")[axis],
                 "fixed_m": fixed, "ranges_m": " ".join(f"[{a:.9f},{b:.9f}]" for a, b in spans),
                 "added_mm": 1000.*difference_length(spans, original), "removed_mm": 1000.*difference_length(original, spans), **info}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, default=bound_owners.REPORTS)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(args.reports / f).resolve() for f in bound_owners.FILES.values()}:
    parser.error("Expected separate CSV output")
  moving_trace.write(args.csv, list(cases(args.directory, args.cache, args.reports)))


if __name__ == "__main__":
  main()
