"""Sight at one transverse station, synthetic only. No physical sensor or control interface."""
from dataclasses import dataclass
import math

import numpy as np

from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_side as side

MID = rays.DEPTH+.30
PLANE = .30
TOUCH = 1.20
HALF = .30
N = 201


def span(points):
  """In the crossing plane, each free sample excludes a 0.6 m box centred within 0.3 m.

  Count only the connected interval containing zero. Unknown space, gaps between
  beams and foreground returns cannot be skipped by a more distant observation.
  """
  x = np.sort(np.asarray(points, dtype=float))
  if x.ndim != 1 or not np.isfinite(x).all():
    raise ValueError("Expected finite transverse positions")
  if not len(x):
    return 0.
  j = int(np.argmin(np.abs(x)))
  if abs(x[j]) >= HALF:
    return 0.
  gaps = np.flatnonzero(np.diff(x) >= 2.*HALF-1e-9)
  k = np.searchsorted(gaps, j)
  low = x[gaps[k-1]+1] if k else x[0]
  high = x[gaps[k]] if k < len(gaps) else x[-1]
  return float(HALF+min(-low, high))


def beams(boxes, front, sign):
  """Closest hit distances before capping range. Uses exactly the two R38 corner origins."""
  if sign not in (-1, 1) or not np.isfinite(front):
    raise ValueError("Invalid pose")
  lateral = sign*side.DX
  origin = .9*sign
  dx, dz = lateral, side.DZ
  nearest = np.full_like(dx, np.inf)
  for b in boxes:
    if b.height >= PLANE:
      a1, a2 = (b.left-origin)/dx, (b.right-origin)/dx
      b1, b2 = (b.front-front)/dz, (b.back-front)/dz
      lo = np.maximum(0., np.maximum(np.minimum(a1, a2), np.minimum(b1, b2)))
      hi = np.minimum(np.maximum(a1, a2), np.maximum(b1, b2))
      nearest = np.where(lo <= hi, np.minimum(nearest, lo), nearest)
  return nearest


def view(front, sign, distances, cap):
  """Use only ranges, pose and calibration. Infinite means the beam is clear to the given cap."""
  if distances.shape != side.DZ.shape or np.isnan(distances).any() or np.any(distances < 0.) or not 0. < cap <= 12.:
    raise ValueError("Invalid range return")
  mid = (MID-front)/side.DZ
  valid = (mid > 0.) & (mid < cap) & (mid < distances-1e-9)
  return sign*(.9+side.DX[valid]*mid[valid])


def optical(camera, boxes, travel):
  """Pass only rays reaching measured ground beyond the crossing and low enough to exclude a box."""
  u, v = camera.u, camera.v
  z = rays.depth(boxes, travel, rays.LEFT, u, v)
  station = MID-travel
  other = u-(rays.RIGHT-rays.LEFT)/z
  disparity = (rays.RIGHT-rays.LEFT)*rays.F/z
  supported = ((other*rays.F+rays.CX >= 96.5) & (disparity >= 16.) & (disparity <= 142.)
               & (rays.depth(boxes, travel, rays.RIGHT, other, v) >= z-1e-9))
  clear = supported & (np.abs(rays.HEIGHT-v*z) < 1e-8) & (z > station+.30) & (station > 0.)
  high = rays.HEIGHT-v*station
  x = rays.LEFT+u*station
  return span(x[clear & (high <= .8)]), span(x[clear & (high <= .30)])


@dataclass(frozen=True)
class Frame:
  camera: rays.Evidence
  buffer: int = 0
  image: float = 0.
  low: float = 0.
  short: float = 0.
  long: float = 0.


def observe(camera, image, surface, travel):
  """The two 8 m probes retain the original veto. The 12 m extension is a separate hypothesis."""
  if not math.isfinite(travel) or travel < 0.:
    raise ValueError("Expected finite forward travel")
  evidence = camera.observe(image, travel) if image is not None else rays.Evidence()
  if surface is None:
    count = 0
  else:
    _, count = side.probe(surface, travel)
  if travel >= rays.LINE:
    return Frame(evidence, count)
  visible, low = optical(camera, image, travel) if image is not None else (0., 0.)
  if surface is None:
    return Frame(evidence, count, visible, low)
  front = travel+rays.moving_replay.BUMPER
  both = [(s, beams(surface, front, s)) for s in (-1, 1)]
  short, long = [span(np.concatenate([view(front, sign, d, cap) for sign, d in both])) for cap in (8., 12.)]
  return Frame(evidence, count, visible, low, short, long)


# Seconds from selecting a release to the assumed edge clearance. No look-ahead from the drive.
CHECKS = {"image": ("image", 4.5), "nose": ("long", 3.1), "eight": ("short", 4.5), "tail": ("long", 4.5), "margin": ("long", 5.5)}
RULES = ("watch", "buffer", *CHECKS)


def required(rule, delay):
  if type(delay) is not int or delay not in (2, 5):
    raise ValueError("Unexpected delay")
  return TOUCH+1.5*(CHECKS[rule][1]+delay/10.)


class Gate:
  """Veto a release if no continuous transverse band covers the assumed time to clear.

  Image-only uses the watch baseline. Supplemental trials keep the buffer
  baseline during the entire trial. A new halt always requires requalification.
  """
  def __init__(self, rule, delay):
    if rule not in RULES:
      raise ValueError("Unknown experiment")
    self.original = side.Advisory("watch" if rule in ("watch", "image") else "buffer")
    self.pending = False
    self.rule = rule
    self.bound = required(rule, delay) if rule in CHECKS else None

  def step(self, frame):
    if self.original.step(frame):
      self.pending = True
    elif self.pending and (self.bound is None or getattr(frame, CHECKS[self.rule][0]) > self.bound):
      self.pending = False
    return self.pending
