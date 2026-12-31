"""Desktop sensitivity to the top of the current detection, with the preceding track held fixed."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast as cf, factor_plane, moving_projection, near_depth

PIXELS = 2.
LIMIT = 20


@dataclass(frozen=True)
class Decision:
  base: factor_plane.Support
  taller: np.ndarray
  shorter: np.ndarray
  selected: np.ndarray


def candidates(values, axis, height, delta):
  """Change only the last lateral position along the ray from the current optical center."""
  if values.ndim != 2:
    raise ValueError("Expected a row per fitted track")
  n = values.shape[1]
  if (not 3 <= n <= 6 or axis.shape != height.shape or height.shape != (len(values),)
      or not np.isfinite(values).all() or not np.isfinite(axis).all() or not np.isfinite(height).all()
      or np.any(height <= PIXELS) or delta not in (PIXELS, -PIXELS)):
    raise ValueError("Invalid lateral history or height perturbation")
  sample = values.astype(float, copy=True)
  sample[:, -1] = axis + (values[:, -1]-axis) * height / (height+delta)
  t = np.arange(n) * cf.DT
  w = t-t.mean()
  fit = (sample @ w) / (w @ w)
  left, right = np.triu_indices(n, 1)
  slope = np.median((sample[:, right]-sample[:, left]) / (t[right]-t[left]), axis=1)
  return (cf.crosses(sample[:, -1], np.clip(fit, -2.5, 2.5), cf.EXTENDED) &
          cf.crosses(sample[:, -1], np.clip(slope, -2.5, 2.5), cf.EXTENDED))


def predict(captures, motion, p2, start=None) -> Decision:
  """Test two endpoint hypotheses. No change to reported depth, identity, prior frames or existing warnings."""
  base = near_depth.predict(captures, motion, p2, start, limit=LIMIT)
  poses = motion.integrated
  frames, ids = moving_projection.capture_ids(captures, len(poses))
  center = np.linalg.solve(p2[:, :3], -p2[:, 3])
  points = moving_projection.apply(poses[frames], captures[:, 2:])
  cameras = moving_projection.apply(poses[frames], np.broadcast_to(center, points.shape))
  inverse = np.linalg.inv(poses)
  z = captures[:, 4] + p2[2, 3]
  if p2[1, 1] <= 0 or np.any(z <= 0.) or not np.array_equal(p2[2, :3], (0., 0., 1.)):
    raise ValueError("Expected rectified projections in front of camera")
  height = 1.70 * p2[1, 1] / z
  foot = (captures[:, 2:] @ p2[1, :3] + p2[1, 3])/z
  eligible = (frames >= (0 if start is None else start)) & (captures[:, 4] <= LIMIT) & ~base.selected & (height > PIXELS)
  groups: dict[int, list[tuple[int, ...]]] = {}
  for i, indices in enumerate(cf.histories(frames, ids)):
    if eligible[i] and len(indices) >= 3:
      groups.setdefault(len(indices), []).append(indices)
  taller = np.zeros_like(eligible)
  shorter = np.zeros_like(eligible)
  for rows in groups.values():
    ix = np.asarray(rows)
    end = ix[:, -1]
    axes = inverse[frames[end], 0] if start is None else np.broadcast_to(inverse[start, 0], (len(end), 4))
    values = np.einsum("ijk,ik->ij", points[ix], axes[:, :3]) + axes[:, 3, None]
    axis = np.einsum("ij,ij->i", cameras[end], axes[:, :3]) + axes[:, 3]
    if not np.allclose(values[:, -1], base.reference.x[end], atol=1e-8, rtol=0.):
      raise ValueError("Misaligned forecast axis")
    taller[end] = candidates(values, axis, height[end], PIXELS) & (foot[end]-height[end] >= PIXELS)
    shorter[end] = candidates(values, axis, height[end], -PIXELS)
  return Decision(base, taller, shorter, base.selected | taller | shorter)
