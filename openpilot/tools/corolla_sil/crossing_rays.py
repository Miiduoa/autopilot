"""Desktop geometric range probe. Simulate two rectified viewpoints, not RGB inference or a real stereo matcher."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import moving_replay

# Approximate the cropped KITTI 0019 color pair by parallel pinholes in a level frame.
F = 718.3351
CX, CY = 600.3891, 181.5122
LEFT, RIGHT = -.06, .47
HEIGHT = 1.70
LINE = 18.
DEPTH = LINE+moving_replay.BUMPER
N = 151
RULES = ("expire", "local", "wide", "low")
RECHECK = ("watch", "revoke")
SCENES = ("stay", "exit", "kneel", "down", "missing", "stale", "return", "pause", "curb", "second", "van", "screen", "false")


@dataclass(frozen=True)
class Box:
  left: float
  right: float
  front: float  # near face, in the original camera frame
  back: float
  height: float


@dataclass(frozen=True)
class Evidence:
  count: int = 0  # observed raised points in the lane
  local: int = 0  # supported lateral strips (out of 6)
  wide: int = 0  # supported strips with flanks (out of 12)
  low: int = 0  # lower sightline through the central 6 strips

  nearby: int = 0  # raised points within the wider opening at the crossing

  @property
  def warning(self):
    return self.count >= 3


@dataclass(frozen=True)
class World:
  scene: moving_replay.Window
  frames: tuple[tuple[Box, ...], ...]


def world(name, kph=20):
  """Generate synthetic people for contact scoring and surfaces for the camera separately."""
  if name not in SCENES:
    raise ValueError(name)
  t = np.arange(N)/10.
  x = np.zeros_like(t)
  h = np.full_like(t, 1.70)
  if name in ("exit", "return", "pause", "curb", "second", "van", "screen"):
    x = np.clip(1.5*(t-5.), 0., 5.)
    if name == "return":
      x = np.interp(t, [0., 5., 6.6, 8.4, 10., 15.], [0., 0., 2.4, 2.4, 0., 0.])
    if name in ("pause", "curb"):
      x = np.interp(t, [0., 5., 6., 8.7, 9.7, 15.], [0., 0., 1.5, 1.5, 0., 0.]) if name == "pause" else np.minimum(x, 1.5)
  if name in ("kneel", "down"):
    h = np.interp(t, [5., 5.8], [1.70, .50 if name == "kneel" else .35])

  actors = [(x, h)]
  if name in ("second", "van"):
    actors.append((np.clip(1.8*(t-9.7), -3.6, 0.), np.full_like(t, 1.65)))
  frames: list[list[Box]] = [[] for _ in range(N)]
  truth = []
  for ident, (path, heights) in enumerate(actors, 1):
    if name != "false":
      person = np.zeros((N, 11))
      person[:, 0], person[:, 1], person[:, 6], person[:, 8] = np.arange(N), ident, path, DEPTH+.30
      truth.append(person)
    for i, (side, height) in enumerate(zip(path, heights, strict=True)):
      # False elevated returns disappear after the stop. Common-mode stale input replaces
      # observations with the empty road for a finite interval, leaving truth untouched.
      if (name == "false" and i >= 55) or (name == "stale" and 55 <= i < 85):
        continue
      frames[i].append(Box(float(side)-.30, float(side)+.30, DEPTH, DEPTH+.60, float(height)))
  if name in ("van", "screen"):
    for frame in frames:
      frame.append(Box(-3.00, -1.20, DEPTH-4.7, DEPTH-.7, 2.10))
  gt = np.concatenate(truth) if truth else np.empty((0, 11))
  scene = moving_replay.Window(0, 0, N-1, kph/3.6, np.repeat(np.eye(4)[None], N, axis=0), gt, gt.copy())
  return World(scene, tuple(map(tuple, frames)))


def depth(boxes, travel, origin, u, v):
  """First intersection at or below the horizon. Y points down from camera to road."""
  if np.any(v <= 0.) or not np.isfinite(travel):
    raise ValueError("Expected downward rays and finite displacement")
  z = HEIGHT/v
  for box in boxes:
    a, b = box.left-origin, box.right-origin
    parallel = np.abs(u) < 1e-12
    slope = np.where(parallel, 1., u)
    start = np.minimum(a/slope, b/slope)
    end = np.maximum(a/slope, b/slope)
    start[parallel] = -np.inf if a <= 0. <= b else np.inf
    end[parallel] = np.inf
    enter = np.maximum(np.maximum(start, (HEIGHT-box.height)/v), max(.10, box.front-travel))
    z = np.where((enter <= box.back-travel) & (enter <= end), np.minimum(z, enter), z)
  return z


class Camera:
  def __init__(self, spacing=10):
    if type(spacing) is not int or not 1 <= spacing <= 20:
      raise ValueError("Invalid sparse grid")
    cols = (np.arange(96.5, 1216., spacing)-CX)/F
    rows = (np.arange(368.5, CY, -spacing)-CY)/F
    self.u, self.v = (a.ravel() for a in np.meshgrid(cols, rows))

  def observe(self, boxes, travel):
    u, v = self.u, self.v
    z = depth(boxes, travel, LEFT, u, v)
    # Both views must reach this point in the crop and disparity range.
    other = u - (RIGHT-LEFT)/z
    disparity = (RIGHT-LEFT)*F/z
    supported = ((other*F+CX >= 96.5) & (disparity >= 16.) & (disparity <= 142.)
                 & (depth(boxes, travel, RIGHT, other, v) >= z-1e-9))
    return classify(u[supported], v[supported], z[supported], DEPTH-travel)


def classify(u, v, z, station):
  """Receive only measured rays and the known forward range of the crosswalk."""
  x, height = LEFT+u*z, HEIGHT-v*z
  raised = (height >= .35) & (np.abs(x) <= .9) & (z <= 20.5)
  # Only actual ground observations beyond the far edge of the crossing qualify.
  # Test the sightline's height at the near edge, not the distance of the ground return.
  clear = (np.abs(height) < 1e-8) & (z > station+.60) & (station > 0.)
  side = LEFT+u*station
  bins = np.floor((side+1.8)/.30).astype(int)
  valid = clear & (bins >= 0) & (bins < 12)
  high = HEIGHT-v*station
  near = np.bincount(bins[valid & (high <= .8)], minlength=12) > 0
  low = np.bincount(bins[valid & (high <= .55)], minlength=12) > 0
  flank = (height >= .35) & (np.abs(x) <= 1.8) & (z >= station-.20) & (z <= station+.80)
  return Evidence(int(raised.sum()), int(near[3:9].sum()), int(near.sum()), int(low[3:9].sum()), int(flank.sum()))


class Gate:
  """No timeouts in the confirmation variants. No state, actor ID or event time from the world."""
  def __init__(self, rule):
    if rule not in RULES+RECHECK:
      raise ValueError(rule)
    self.rule = rule
    self.on = self.released = False
    self.silent = self.streak = 0

  def receive(self, evidence):
    withdrawn = self.released and ((self.rule == "watch" and evidence.nearby >= 3) or (self.rule == "revoke" and evidence.wide < 12))
    if evidence.warning or withdrawn:
      self.released = False
      self.on = True
      self.silent = self.streak = 0
    elif self.on:
      self.silent += 1
      if self.silent > 10:
        seen = {"expire": True, "local": evidence.local == 6, "wide": evidence.wide == 12,
                "low": evidence.low == 6}["wide" if self.rule in RECHECK else self.rule]
        self.streak = self.streak+1 if seen else 0
        if self.rule == "expire" or self.streak >= 3:
          self.on = False
          self.released = True
    return self.on
