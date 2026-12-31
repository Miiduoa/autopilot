"""Offline KITTI stereo experiment. Inputs are current grids and camera poses only."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import parallax_motion as pm

WINDOW = 11  # one second between endpoints at the assumed 10 Hz
MIN_POINTS = pm.HISTORY+1  # strictly more evidence than can fit in the reference window


@dataclass(frozen=True)
class Estimate:
  vx: float
  uncertainty: float
  valid: bool


def fit(times, positions, axes, rotation):
  """Project a fitted velocity and a grid-rounding perturbation onto the current lateral axis."""
  if (times.ndim != 1 or len(times) < 2 or len(times) > WINDOW or positions.shape != (len(times), 3)
      or axes.shape != (len(times), 3, 2) or rotation.shape != (3, 3)
      or any(not np.isfinite(a).all() for a in (times, positions, axes, rotation))
      or not np.issubdtype(times.dtype, np.integer) or np.any(np.diff(times) <= 0)
      or np.any(np.diff(times) > 2) or times[-1]-times[0] >= WINDOW):
    raise ValueError("Expected a single finite one-second track, allowing one missed frame per link")
  seconds = .1*(times-times.mean())
  offsets = positions-positions.mean(axis=0)
  v = seconds @ offsets/(seconds @ seconds)
  error = (offsets-seconds[:, None]*v) @ rotation[:, 0]
  # Half cell in the lateral and depth directions of each contributing camera.
  bound = np.abs(rotation[:, 0] @ axes) @ np.array([.05, .125])
  sensitivity = abs(seconds) @ bound / (seconds @ seconds)
  return Estimate(float(v @ rotation[:, 0]), float(sensitivity),
                  bool(abs(error).max() <= .18 and np.linalg.norm(v) <= 3.5))


def stage(x, size, estimate):
  """Reference filter, in evaluation order. Already central does not imply an unprotected frame."""
  if abs(x) <= pm.WIDTH:
    return "central"
  if size < 4:
    return "short"
  if estimate is None:
    raise ValueError("Missing reference fit")
  if not estimate.valid:
    return "rejected"
  speed = -np.sign(x)*estimate.vx
  if speed <= 0.:
    return "away"
  if speed < .45:
    return "slow"
  return "hit" if abs(x)-pm.WIDTH <= pm.HORIZON*speed else "far"


def supplemental(x, estimate):
  if estimate is None or not estimate.valid or abs(x) <= pm.WIDTH:
    return False
  speed = -np.sign(x)*estimate.vx
  return bool(speed > estimate.uncertainty and abs(x)-pm.WIDTH <= pm.HORIZON*speed)


@dataclass(frozen=True)
class Frame:
  local: pm.Tracks
  base: np.ndarray
  plus: np.ndarray
  reasons: list[str]
  fits: list[Estimate | None]
  sizes: list[int]


class Predictor:
  """Keep the original tracker unchanged, maintain a second history for each anonymous peak ID."""
  def __init__(self):
    self.tracker = pm.Tracker()
    self.history = {}

  def step(self, grid, pose):
    t = self.tracker.t
    current = self.tracker.step(grid, pose)
    local = current.local(pose)
    local.xyz[:] = local.xyz.round(6)
    base = np.zeros(len(local.ids), bool)
    base[local.entering()[0]] = True
    plus = base.copy()
    self.history = {k: values for k, values in self.history.items() if k in self.tracker.live}
    reasons, fits, sizes = [], [], []
    rot = pose[:3, :3]
    for i, key in enumerate(current.ids):
      history = [sample for sample in self.history.get(key, ()) if sample[0] > t-WINDOW]
      history.append((t, current.xyz[i].copy(), rot[:, [0, 2]]))
      self.history[key] = history
      sizes.append(len(history))
      x = local.xyz[i, 0]
      original = None
      extra = None
      if len(history) >= 4:
        stamps, points, axes = map(np.asarray, zip(*history, strict=True))
        now = stamps > t-pm.HISTORY
        if now.sum() != local.size[i]:
          raise ValueError("Disagreement about reference history length")
        if now.sum() >= 4:
          original = fit(stamps[now], points[now], axes[now], rot)
        if len(history) >= MIN_POINTS:
          extra = fit(stamps, points, axes, rot)
      reason = stage(x, local.size[i], original)
      if (reason == "hit") != base[i]:
        raise ValueError("Reference prediction attribution mismatch")
      reasons.append(reason)
      fits.append(extra)
      plus[i] |= supplemental(x, extra)
    return Frame(local, base, plus, reasons, fits, sizes)
