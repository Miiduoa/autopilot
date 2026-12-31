"""Additional offline crossing check with a constant forward coordinate.

Reproject each preceding detection ray onto a plane through the latest
estimated depth, using the full camera motion. Only additions to the 1.7 s
forecast are tested. The estimate is diagnostic, not a 3-D reconstruction.
"""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast as cf
from openpilot.tools.corolla_sil.moving_projection import apply, capture_ids


@dataclass(frozen=True)
class Support:
  reference: cf.Forecast
  speed: np.ndarray
  slope: np.ndarray
  valid: np.ndarray
  selected: np.ndarray


def speeds(points, centers):
  """Lateral speed under the fixed-Z hypothesis in one common frame, using chronological samples."""
  if (points.ndim != 2 or points.shape[1] != 3 or not 3 <= len(points) <= 6 or centers.shape != points.shape or
      not np.isfinite(points).all() or not np.isfinite(centers).all()):
    raise ValueError("Expected three to six finite detections and their corresponding camera centers")
  ray = points - centers
  depth = points[-1, 2] - centers[:, 2]
  if np.any(ray[:, 2] <= 0.) or np.any(depth <= 0.):
    return None
  x = centers[:, 0] + ray[:, 0] * (depth/ray[:, 2])
  times = cf.DT * np.arange(len(x))
  w = times - times.mean()
  fit = (w @ (x - x.mean())) / (w @ w)
  a, b = np.triu_indices(len(x), 1)
  median = np.median((x[b] - x[a]) / (times[b] - times[a]))
  return tuple(np.clip([fit, median], -2.5, 2.5))


def predict(captures, motion, p2, start=None):
  """Use only consecutive observations up to collection time. No future frames or person labels."""
  if p2.shape != (3, 4) or not np.isfinite(p2).all() or np.linalg.matrix_rank(p2[:, :3]) != 3:
    raise ValueError("Invalid camera matrix")
  poses = motion.integrated
  frames, ids = capture_ids(captures, len(poses))
  pred = cf.forecast(captures, motion, start)
  center = np.linalg.solve(p2[:, :3], -p2[:, 3])
  cameras = apply(poses[frames], np.broadcast_to(center, (len(frames), 3)))
  points = apply(poses[frames], captures[:, 2:])
  inverse = np.linalg.inv(poses)
  vx, slope = np.zeros((2, len(captures)))
  valid = np.zeros(len(captures), dtype=bool)
  for i, seq in enumerate(cf.histories(frames, ids)):
    if pred.original[i] or not pred.proposed[i]:
      continue
    base = start if start is not None else frames[i]
    transform = np.broadcast_to(inverse[base], (len(seq), 4, 4))
    rows = list(seq)
    uv = speeds(apply(transform, points[rows]), apply(transform, cameras[rows]))
    if uv is not None:
      vx[i], slope[i] = uv
      valid[i] = True
  agrees = valid & cf.crosses(pred.x, vx, cf.EXTENDED) & cf.crosses(pred.x, slope, cf.EXTENDED)
  return Support(pred, vx, slope, valid, pred.original | (pred.proposed & agrees))
