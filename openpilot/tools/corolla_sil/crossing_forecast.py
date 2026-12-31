"""Compare two pedestrian crossing horizons on recorded observations, for desktop SIL only.

No labels, IDs from annotations, future images, or simulated vehicle states
are used by this diagnostic. It produces candidate detections, never commands.
"""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil.kitti_motion import DT, Motion
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_projection import apply, capture_ids, track_velocity

BAND = 1.20
HORIZON = LAG * DT + 1.5
EXTENDED = HORIZON + 1.5


@dataclass(frozen=True)
class Forecast:
  x: np.ndarray
  z: np.ndarray
  vx: np.ndarray
  slope: np.ndarray
  count: np.ndarray
  original: np.ndarray
  proposed: np.ndarray


def histories(frames: np.ndarray, tracks: np.ndarray):
  """Use only consecutive detections, including history before a scoring window."""
  prior: dict[int, list[int]] = {}
  for i, (f, uid) in enumerate(zip(frames, tracks, strict=True)):
    rows = prior.setdefault(int(uid), [])
    if rows and frames[rows[-1]] != f - 1:
      rows.clear()
    rows.append(i)
    if len(rows) > 6:
      rows.pop(0)
    yield tuple(rows)


def crosses(x: np.ndarray, vx: np.ndarray, horizon: float) -> np.ndarray:
  end = x + horizon * vx
  # Preserve the exact existing 1.7 s comparison. For the new horizon only,
  # absorb rounding when a fitted endpoint lies on the inclusive boundary.
  limit = BAND + (1e-10 if horizon == EXTENDED else 0.)
  return (np.minimum(x, end) <= limit) & (np.maximum(x, end) >= -limit)


def forecast(captures: np.ndarray, motion: Motion, start: int | None = None) -> Forecast:
  """Use a fixed straight axis from start, or the current camera axes at each capture.

  With a fixed origin only outputs at and after start are valid. Older
  detections provide warm history but are never offered as candidates.
  """
  poses = motion.integrated
  frames, tracks = capture_ids(captures, len(poses))
  if start is not None and (type(start) is not int or not 0 <= start < len(poses)):
    raise ValueError("Unknown camera origin")
  world = apply(poses[frames], captures[:, 2:])
  velocity = track_velocity(frames, tracks, world)
  if start is None:
    x, _, z = captures[:, 2:].T
    axes = np.linalg.inv(poses[frames])[:, 0, :3]
    speed = np.einsum("ij,ij->i", velocity, axes)
  else:
    inverse = np.linalg.inv(poses[start])
    axes = np.broadcast_to(inverse[0, :3], velocity.shape)
    x, _, z = apply(inverse @ poses[frames], captures[:, 2:]).T
    speed = velocity @ inverse[0, :3]
  vx = np.clip(speed, -2.5, 2.5)
  slope = np.zeros(len(vx))
  count = np.zeros(len(vx), dtype=int)
  for i, rows in enumerate(histories(frames, tracks)):
    count[i] = len(rows)
    if len(rows) >= 3:
      # Median of all pairwise slopes along the same lateral axis.
      samples = world[list(rows)] @ axes[i]
      left, right = np.triu_indices(len(rows), 1)
      slope[i] = np.median((samples[right] - samples[left]) / ((right - left) * DT))
  slope = np.clip(slope, -2.5, 2.5)
  eligible = frames >= (0 if start is None else start)
  original = eligible & crosses(x, vx, HORIZON)
  extra = eligible & (count >= 3) & crosses(x, vx, EXTENDED) & crosses(x, slope, EXTENDED)
  return Forecast(x, z, vx, slope, count, original, original | extra)


def confirmed(captures: np.ndarray, pred: Forecast) -> np.ndarray:
  """Only the additional warnings need support from the immediately preceding capture.

  Use the ungated proposals for support, so a prior unconfirmed warning
  can be followed by a confirmed one. Do not carry support across gaps.
  """
  if (pred.original.shape != (len(captures),) or pred.proposed.shape != pred.original.shape
      or pred.original.dtype != bool or pred.proposed.dtype != bool or np.any(pred.original & ~pred.proposed)):
    raise ValueError("Inconsistent crossing decisions")
  frames, tracks = capture_ids(captures, int(captures[-1, 0]) + 1 if len(captures) else 0)
  selected = pred.original.copy()
  for i, rows in enumerate(histories(frames, tracks)):
    if len(rows) >= 2 and pred.proposed[rows[-2]] and pred.proposed[i]:
      selected[i] = True
  return selected
