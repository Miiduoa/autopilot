"""Range-derived supplemental stop positions. Only for the synthetic desktop crossing experiment."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as body, crossing_rays as rays, crossing_side as side, moving_replay

MODES = ("fixed", "optical", "retain", "spread", "memory")
BEYOND = rays.LINE+.60


@dataclass(frozen=True)
class Sample:
  original: body.Frame
  optical: float | None = None
  corners: float | None = None


def estimate(stations):
  """First 10 cm bin with at least three hits, excluding the original crossing."""
  values = np.asarray(stations, dtype=float)
  if values.ndim != 1 or not np.all(np.isfinite(values)):
    raise ValueError("Expected finite forward distances")
  bins, n = np.unique(np.floor(values*10.+1e-8), return_counts=True)
  supported = bins[(bins > 10.*BEYOND) & (n >= 3)]
  return float(supported[0]/10.) if len(supported) else None


def stereo(camera, image, travel, bias):
  """Simulated left/right range support and raised returns, same mask as crossing_rays."""
  if image is None:
    return None, 0
  u, v = camera.u, camera.v
  z = rays.depth(image, travel, rays.LEFT, u, v)
  other = u-(rays.RIGHT-rays.LEFT)/z
  disparity = (rays.RIGHT-rays.LEFT)*rays.F/z
  supported = ((other*rays.F+rays.CX >= 96.5) & (disparity >= 16.) & (disparity <= 142.)
               & (rays.depth(image, travel, rays.RIGHT, other, v) >= z-1e-9))
  x, height = rays.LEFT+u*z, rays.HEIGHT-v*z
  hits = supported & (height >= .35) & (np.abs(x) <= .9) & (z <= 20.5)
  return estimate(z[hits]+travel-moving_replay.BUMPER+bias), int(hits.sum())


def planar(surface, travel, bias):
  """Two hypothetical 12 m probes. No IDs, semantics or unobserved surfaces in the estimate."""
  if surface is None:
    return None
  both = []
  for sign in (-1, 1):
    depth = body.beams(surface, travel+moving_replay.BUMPER, sign)
    valid = (depth <= 12.) & (side.DZ > 0.) & (np.abs(.9+side.DX*depth) <= 2.7)
    both.append(travel+side.DZ[valid]*depth[valid]+bias)
  return estimate(np.concatenate(both))


class Positions:
  """Keep the original veto first. Accumulate only in designated experiments, never use future data."""
  def __init__(self, mode, delay):
    if mode not in MODES:
      raise ValueError("Unexpected policy")
    self.mode = mode
    self.gate = body.Gate("margin", delay)
    self.saved: set[float] = set()

  def step(self, data: Sample):
    original = (rays.LINE,) if self.gate.step(data.original) else ()
    if self.mode == "fixed":
      return original
    if self.mode in ("spread", "memory"):
      terms = data.optical, data.corners
    else:
      terms = (data.optical,)
    if self.mode in ("optical", "spread"):
      self.saved.clear()
    for term in terms:
      if term is not None:
        if not np.isfinite(term) or term <= BEYOND:
          raise ValueError("Invalid supplemental position")
        self.saved.add(term)
    return (*original, *sorted(self.saved))
