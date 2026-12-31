"""Pedestrian walks away to the right then either waits or turns at the same place. Desktop only."""
from dataclasses import replace

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as body, crossing_rays as rays, crossing_side as side

# Centimetres, exactly reachable on the 10 Hz clock walking out at 1.5 m/s.
ENDS = (240, 360, 510, 630, 720, 840, 900, 960, 1050, 1140)
SPEEDS = (0, 15, 25, 35)  # displacement per tick, in cm
PARTS = ("exit", "false", "curb", "screen", "van", "second", "down", "stale", "missing", "turn116", "far94")


def cases():
  return (*PARTS, *(f"x{x}_{s}" for x in ENDS for s in SPEEDS))


def extend(old):
  gt = old.scene.gt
  extra = np.repeat(gt[gt[:, 0] == rays.N-1], body.N-rays.N, axis=0)
  if len(extra):
    extra[:, 0] = np.tile(np.arange(rays.N, body.N), len(extra)//(body.N-rays.N))
  data = np.vstack((gt, extra))
  scene = replace(old.scene, end=body.N-1, poses=np.repeat(np.eye(4)[None], body.N, axis=0), gt=data, gps_gt=data.copy())
  return rays.World(scene, old.frames+(old.frames[-1],)*(body.N-rays.N))


def path(end, speed):
  if end not in ENDS or speed not in SPEEDS:
    raise ValueError("Invalid path")
  t = np.arange(body.N)
  x = np.clip((t-50)*15, 0, end)
  x = np.maximum(0, x-np.maximum(0, t-50-end//15)*speed)
  return x/100.


def walker(x, heights=None, offset=0.):
  source = extend(rays.world("stay"))
  gt = source.scene.gt.copy()
  gt[:, 6] = x
  gt[:, 8] += offset
  if heights is None:
    heights = np.full(len(x), 1.7)
  frames = tuple((rays.Box(m-.30, m+.30, rays.DEPTH+offset, rays.DEPTH+.60+offset, h),) for m, h in zip(x, heights, strict=True))
  return rays.World(replace(source.scene, gt=gt, gps_gt=gt.copy()), frames)


class Sensor:
  def __init__(self, name, world=None):
    if world is None:
      if name in PARTS:
        world = extend(side.scene(name))
      else:
        world = walker(path(*map(int, name[1:].split("_"))))
    self.name, self.world = name, world
    self.image: list[tuple[rays.Box, ...] | None] = list(world.frames)
    self.surface: list[tuple[rays.Box, ...] | None] = list(world.frames)
    if name == "missing":
      self.image[55:] = [None]*(body.N-55)
    if name == "stale":
      self.surface[:] = list(extend(rays.world("stay")).frames)
    if name == "false":
      self.surface[:] = [()]*body.N
    self.memory = {}
    self.camera = rays.Camera()

  def capture(self, i, travel):
    if not 0 <= i < body.N:
      raise ValueError("Capture outside window")
    key = (i, travel)
    if key not in self.memory:
      self.memory[key] = body.observe(self.camera, self.image[i], self.surface[i], travel)
    return self.memory[key]
