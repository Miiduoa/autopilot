"""Ideal horizontal corner range probes for an offline crossing experiment. No hardware interface."""
from dataclasses import dataclass, replace

import numpy as np

from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_rays_sweep as sweep

TURNS = tuple(f"turn{t}" for t in sweep.TURNS)
FAR = ("far86", "far94", "far108")
CLEAR = ("exit", "linger", "distant", "curb", "screen", "false")
HAZARD = ("second", "van", "missing", "stale", "down")
NAMES = TURNS+FAR+CLEAR+HAZARD
RULES = ("watch", "wait", "scan", "both", "buffer")
ANGLES = np.deg2rad(np.arange(-89.5, 180., 1.))
DX, DZ = np.sin(ANGLES), np.cos(ANGLES)
CAP = 8.0
HEIGHT = .30


def scene(name):
  if name not in NAMES:
    raise ValueError("Unrecognized trial")
  if name in TURNS:
    return sweep.scene(int(name[4:]))
  if name not in (*FAR, "linger", "distant"):
    return rays.world(name)
  original = rays.world("return")
  t = np.arange(rays.N)/10.
  side = 2.4 if name == "linger" else 3.6
  path = np.clip(1.5*(t-5.), 0., side)
  if name in FAR:
    path -= np.clip(1.5*(t-int(name[3:])/10.), 0., side)
  frames = tuple((replace(b, left=float(x)-.30, right=float(x)+.30),)
                 for x, (b,) in zip(path, original.frames, strict=True))
  gt = original.scene.gt.copy()
  gt[:, 6] = path
  return rays.World(replace(original.scene, gt=gt, gps_gt=gt.copy()), frames)


def returns(boxes, front, sign):
  """First return on each beam, at the left or right **front** corner.

  Positive angles point outward, negatives look across the nose. No ray
  traverses the ego rectangle. Stops at the closest obstacle, not the nearest
  object of a chosen type. Output contains no type or track ID.
  """
  if sign not in (-1, 1) or not np.isfinite(front):
    raise ValueError("Bad corner pose")
  origin = sign*.90
  lateral = sign*DX
  distance = np.full_like(DX, np.inf)
  for box in boxes:
    if box.height < HEIGHT:
      continue
    a, b = (box.left-origin)/lateral, (box.right-origin)/lateral
    c, d = (box.front-front)/DZ, (box.back-front)/DZ
    start = np.maximum(np.minimum(a, b), np.minimum(c, d))
    end = np.minimum(np.maximum(a, b), np.maximum(c, d))
    distance = np.minimum(distance, np.where((end >= 0.) & (end >= start), np.maximum(start, 0.), np.inf))
  valid = distance <= CAP
  return np.column_stack((origin+lateral[valid]*distance[valid], front+DZ[valid]*distance[valid]))


@dataclass(frozen=True)
class Sample:
  camera: rays.Evidence
  scan: int = 0
  buffer: int = 0


def probe(boxes, travel):
  hits = np.vstack([returns(boxes, travel+rays.moving_replay.BUMPER, s) for s in (-1, 1)])
  cross = (hits[:, 1] >= rays.DEPTH-.20) & (hits[:, 1] <= rays.DEPTH+.80)
  width = np.abs(hits[cross, 0])
  return int((width <= 1.80).sum()), int((width <= 2.70).sum())


class Sensor:
  """The depth camera and supplemental probe see the same world with distinct injected faults."""
  def __init__(self, name):
    self.name = name
    self.world = scene(name)
    self.surface = self.world.frames
    if name == "false":
      self.surface = ((),)*rays.N
    elif name == "stale":
      self.surface = rays.world("stay").frames
    self.camera = rays.Camera()
    self.memory = {}

  def capture(self, i, travel):
    if not 0 <= i < rays.N or not np.isfinite(travel) or travel < 0.:
      raise ValueError("Expected a finite forward path")
    if (i, travel) not in self.memory:
      image = (rays.Evidence() if self.name == "missing" and i >= 55
               else self.camera.observe(self.world.frames[i], travel))
      self.memory[i, travel] = Sample(image, *probe(self.surface[i], travel))
    return self.memory[i, travel]


class Advisory:
  """Add a veto only. A missing corner observation cannot remove a camera veto."""
  def __init__(self, rule):
    if rule not in RULES:
      raise ValueError("Unrecognized policy")
    self.original = rays.Gate("watch")
    self.rule = rule
    self.wait = 0

  def step(self, frame):
    baseline = self.original.receive(frame.camera)
    if baseline and self.rule in ("wait", "both"):
      self.wait = 10
    dwell = self.wait > 0
    if not baseline and dwell:
      self.wait -= 1
    veto = (self.rule in ("scan", "both") and frame.scan >= 3) or (self.rule == "buffer" and frame.buffer >= 3)
    return baseline or dwell or veto
