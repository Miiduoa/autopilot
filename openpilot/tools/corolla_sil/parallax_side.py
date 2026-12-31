"""Desktop KITTI side visibility geometry. Label cuboids and pinhole limits, never detector inputs."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.tools.corolla_sil import parallax_near_geometry as geom

SENSORS = ("ox03c10", "os04c10")
LENSES = ("narrow_road", "wide_road")
CODES = "XLRBMDHV"


@lru_cache
def faces(n):
  """Sample face interiors on a unit half-size box. More samples on the vertical dimension."""
  if type(n) is not int or n < 2 or n > 24:
    raise ValueError("Invalid sampling density")
  grid = [(np.arange(k)+.5)*2/k-1 for k in (n, 2*n, n)]
  points = []
  for axis in range(3):
    for sign in (-1, 1):
      vectors = [c if j != axis else np.array([float(sign)]) for j, c in enumerate(grid)]
      points.append(np.array(np.meshgrid(*vectors, indexing="ij")).reshape(3, -1).T)
  return np.vstack(points)


def visible_side(camera, scene, i, unit):
  local = (camera-scene.centers[i]) @ scene.axes[i]
  return np.any((abs(unit) == 1.) & (unit*local > scene.radius[i]), axis=1)


def obstructed(camera, points, scene, i):
  """For each ray segment, intersect all other oriented boxes. No interpolation across time."""
  near = scene.centers[:, 2] - np.linalg.norm(scene.radius, axis=1)
  check = near <= points[:, 2].max()
  check[i] = False
  hit = np.zeros(len(points), bool)
  for j in np.flatnonzero(check):
    axes = scene.axes[j]
    center = scene.centers[j]
    local_camera = (camera-center) @ axes
    local_points = (points-center) @ axes
    if ((np.minimum(local_points.min(axis=0), local_camera) > scene.radius[j]).any()
        or (np.maximum(local_points.max(axis=0), local_camera) < -scene.radius[j]).any()):
      continue
    hit |= geom.blocked(local_camera, local_points, -scene.radius[j], scene.radius[j])
  return hit


def within(uv):
  u, v = uv.T
  return (u >= 96.5) & (u <= 1214.5) & (v >= 98.5) & (v <= 368.5)


def device(visible):
  """Nominal projective comparison only. Both lenses share an assumed KITTI reference centre and orientation."""
  value = 0
  for j, sensor in enumerate(SENSORS):
    for k, lens in enumerate(LENSES):
      c = getattr(DEVICE_CAMERAS["tizi", sensor], lens)
      pixels = visible @ c.intrinsics.T
      uv = pixels[:, :2]/pixels[:, 2:]
      if ((uv >= 0.) & (uv < c.size)).all(axis=1).any():
        value |= 1 << (j*2+k)
  return value


@dataclass(frozen=True)
class Geometry:
  stage: str
  searched: int
  clear: int
  left_free: bool
  right_free: bool
  device: int


def assess(scene, i, left, right, n=5, *, compare=True):
  unit = faces(n)
  points = scene.centers[i] + (unit*scene.radius[i]) @ scene.axes[i].T
  if not np.isfinite(points).all() or np.any(points[:, 2] <= .1):
    raise ValueError("Unsupported box on the camera plane")
  l, r = geom.origin(left), geom.origin(right)
  a, b = geom.project(left, points), geom.project(right, points)
  lc = within(a) & visible_side(l, scene, i, unit)
  rc = within(b) & visible_side(r, scene, i, unit)
  both = lc & rc
  usable = both & (a[:, 0] >= 240.5)
  d = a[:, 0]-b[:, 0]
  matched = usable & (d >= 16.) & (d <= 142.)
  lf, rf = lc.copy(), rc.copy()
  if lc.any():
    lf[lc] &= ~obstructed(l, points[lc], scene, i)
  if rc.any():
    rf[rc] &= ~obstructed(r, points[rc], scene, i)
  actual = matched & lf & rf
  if not both.any():
    stage = "XLRB"[int(lc.any())+2*int(rc.any())]
  elif not usable.any():
    stage = "M"
  elif not matched.any():
    stage = "D"
  else:
    stage = "V" if actual.any() else "H"
  sensors = 0
  if compare:
    origin = np.zeros(3)
    p = points[visible_side(origin, scene, i, unit)]
    sensors = device(p[~obstructed(origin, p, scene, i)])
  return Geometry(stage, int(matched.sum()), int(actual.sum()), bool(lf.any()), bool(rf.any()), sensors)


def identify(scene, p):
  mask = scene.pedestrian & (scene.centers[:, 0] == p[6]) & (scene.centers[:, 2] == p[8])
  indices = np.flatnonzero(mask & (abs(scene.centers[:, 1]+scene.radius[:, 1]-p[7]) < 1e-8))
  if len(indices) != 1:
    raise ValueError("Ambiguous pedestrian cuboid")
  return int(indices[0])
