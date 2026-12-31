"""Offline geometric clearance for labeled pedestrians on a straight replay."""
from itertools import product

import numpy as np

from openpilot.tools.corolla_sil.crowd_score import EPS, HIGH, LOW, _first_contact

CORNERS = np.array(list(product(*zip(LOW, HIGH, strict=True))))


def closest(gt: np.ndarray, front: np.ndarray) -> tuple[float, float, int] | None:
  """Minimum gap in meters, earliest time in seconds and lowest tied ID.

  gt uses 10 Hz KITTI pedestrian rows. front is the absolute bumper Z at
  100 Hz, beginning at the same instant, with car center X fixed at zero.
  Interpolate only between adjacent labels of the same ID. No observation
  is extrapolated through a gap, before a first label or after a last one.
  """
  if (gt.ndim != 2 or gt.shape[1] < 9 or front.ndim != 1 or not len(front) or
      gt.dtype.kind not in "iuf" or front.dtype.kind not in "iuf" or not np.isfinite(front).all()):
    raise ValueError("Expected pedestrian rows and a finite 100 Hz bumper trace")
  if not len(gt):
    return None
  # Reuse the contact oracle, including its validation and closed-interval
  # rules. A crossing need not pass near any endpoint or corner.
  gt = gt.astype(float, copy=False)
  front = front.astype(float, copy=False)
  hit, actors, _ = _first_contact(gt, front, 0.)
  if hit is not None:
    return 0., hit, actors[0]

  points = gt[np.lexsort((gt[:, 0], gt[:, 1]))][:, [0, 1, 6, 8]]
  frame, ids = points[:, 0], points[:, 1]
  adjacent = np.r_[(np.diff(ids) == 0) & (np.diff(frame) == 1), False]
  offset = adjacent[:, None] * np.arange(11)
  ticks = 10 * frame.astype(int)[:, None] + offset
  xz = points[:, 2:]
  delta = xz[np.arange(len(points)) + adjacent] - xz
  relative = xz[:, None, :] + delta[:, None, :] * (offset / 10.)[:, :, None]
  relative[:, :, 1] -= front[ticks]

  # For disjoint planar segments and a closed rectangle there is always a
  # minimizing endpoint or corner. Test all tick endpoints against the box,
  # then project each box corner onto each relative-motion segment. Parallel
  # minima are covered at both ends, so we can select the earliest time.
  gaps = relative - relative.clip(LOW, HIGH)
  distances = [np.hypot(gaps[:, :, 0], gaps[:, :, 1])]
  times = [ticks]
  start = relative[:, :-1]
  step = np.diff(relative, axis=1)
  length2 = (step * step).sum(axis=2)
  for corner in CORNERS:
    target = corner - start
    fraction = np.divide((target * step).sum(axis=2), length2, out=np.zeros_like(length2), where=length2 > 0.).clip(0., 1.)
    residual = target - fraction[:, :, None] * step
    distances.append(np.hypot(residual[:, :, 0], residual[:, :, 1]))
    times.append(ticks[:, :-1] + fraction)

  distance = np.concatenate(distances, axis=1)
  minimum = float(distance.min())
  row, col = np.nonzero(distance <= minimum + EPS)
  seconds = np.concatenate(times, axis=1)[row, col] / 100.
  earliest = float(seconds.min())
  return minimum, earliest, int(ids[row[seconds <= earliest + EPS]].min())
