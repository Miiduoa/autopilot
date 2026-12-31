"""A deterministic, synthetic pinhole camera for desktop KITTI experiments.

The world consists of opaque annotated cuboids. Only visible pedestrian pixel
bounds leave the synthetic sensor. This is not an RGB detector or a reconstruction
of unobserved actors. There is no extrapolation at the end of a track.
"""
from dataclasses import dataclass
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from openpilot.tools.corolla_sil import focus_new, kitti_labels, kitti_moving, kitti_motion, moving_replay
from openpilot.tools.corolla_sil.pedestrian_eval import verified

SIGNS = np.array(list(product((-1., 1.), repeat=3)))
NEAR = .1  # m, optical axis
SAMPLES = {**focus_new.SAMPLES, **kitti_moving.SAMPLES}


@dataclass(frozen=True)
class Actors:
  centers: np.ndarray
  axes: np.ndarray
  radius: np.ndarray
  pedestrian: np.ndarray


def actors(rows):
  """Build KITTI boxes in the capture camera, ordered by geometry, without identities."""
  rows = np.asarray(sorted(rows), dtype=float).reshape(-1, 8)
  if (not np.isfinite(rows).all() or np.any(rows[:, 3:6] <= 0.) or np.any(np.abs(rows[:, 6]) > np.pi)
      or not np.isin(rows[:, 7], (0, 1)).all()):
    raise ValueError("Invalid 3D annotation")
  centers = rows[:, :3].copy()
  radius = rows[:, (5, 3, 4)]*.5  # box axes are length, height, width
  centers[:, 1] -= radius[:, 1]  # source position is the bottom center, Y points down
  c, s = np.cos(rows[:, 6]), np.sin(rows[:, 6])
  axes = np.zeros((len(rows), 3, 3))
  axes[:, 0, 0], axes[:, 2, 2], axes[:, 1, 1] = c, c, 1.
  axes[:, 0, 2], axes[:, 2, 0] = s, -s
  return Actors(centers, axes, radius, rows[:, 7].astype(bool))


def frames(directory: Path, key: int, seq: kitti_labels.Sequence):
  """All annotated objects except DontCare occlude. Pedestrian is the scoring class."""
  source = verified(directory/"data_tracking_label_2.zip", kitti_labels.LABELS_SHA)
  with ZipFile(BytesIO(source)) as archive:
    lines = archive.read(f"training/label_02/{key:04d}.txt").decode("ascii").splitlines()
  groups = [[] for _ in range(seq.frames)]
  check = []
  for line in lines:
    label = line.split()
    if label[2] == "DontCare":
      continue
    t = int(label[0])
    target = label[2] == "Pedestrian"
    h, w, length, x, y, z, yaw = map(float, label[10:])
    groups[t].append((x, y, z, h, w, length, yaw, target))
    if target:
      check.append((t, int(label[1]), x, y, z))
  np.testing.assert_array_equal(np.asarray(sorted(check)).reshape(-1, 5), seq.people[:, (0, 1, 6, 7, 8)])
  return [actors(group) for group in groups]


@dataclass(frozen=True)
class SensorFrame:
  boxes: np.ndarray  # visible bounds; no ID, distance or depth order
  rendered: int
  hidden: int
  partial: int


def intersect(u, v, axis, offset, radius):
  """Closest intersection of each ray with an oriented box, clipped at the near plane.

  u and v are normalized 1-D pixel coordinates, direction is [u,v,1].
  axis has the three local unit vectors as its columns. offset is the
  optical-center position in local box coordinates.
  """
  shape = len(v), len(u)
  lo = np.full(shape, NEAR)
  hi = np.full(shape, np.inf)
  for i in range(3):
    direction = axis[0, i]*u[None, :] + axis[1, i]*v[:, None] + axis[2, i]
    parallel = np.abs(direction) < 1e-12
    direction[parallel] = 1.
    a = (-radius[i]-offset[i])/direction
    b = (radius[i]-offset[i])/direction
    left, right = np.minimum(a, b), np.maximum(a, b)
    left[parallel] = -np.inf
    right[parallel] = np.inf if abs(offset[i]) <= radius[i] else -np.inf
    np.maximum(lo, left, out=lo)
    np.minimum(hi, right, out=hi)
  lo[hi < lo] = np.inf
  return lo


class Camera:
  def __init__(self, p2, width, height, step=2):
    if (p2.shape != (3, 4) or not np.isfinite(p2).all() or p2[0, 1] != 0. or p2[1, 0] != 0. or
        not np.array_equal(p2[2, :3], [0., 0., 1.]) or p2[0, 0] <= 0 or p2[1, 1] <= 0 or
        any(type(x) is not int or x <= 0 for x in (width, height, step)) or step > min(width, height)):
      raise ValueError("Expected rectified camera and valid sampling cells")
    self.origin = np.linalg.solve(p2[:, :3], -p2[:, 3])
    self.x, self.y = [np.append(np.arange(0, n, step), n) for n in (width, height)]
    self.u, self.v = [((edges[:-1]+edges[1:])*.5-p2[i, 2])/p2[i, i] for i, edges in enumerate((self.x, self.y))]

  def observe(self, scene: Actors, transform, min_height, min_fraction=.5) -> SensorFrame:
    """Transform the present scene from recorded to synthetic reference camera coordinates."""
    if (transform.shape != (4, 4) or not np.isfinite(transform).all() or min_height <= 0 or not np.isfinite(min_height)
        or not 0. <= min_fraction <= 1.):
      raise ValueError("Invalid camera pose or thresholds")
    centers = scene.centers @ transform[:3, :3].T + transform[:3, 3] - self.origin
    axes = transform[:3, :3] @ scene.axes
    corners = centers[:, None] + (SIGNS*scene.radius[:, None]) @ axes.swapaxes(-2, -1)
    depth = corners[:, :, 2]
    projected = corners[:, :, :2]/np.maximum(NEAR, depth[:, :, None])
    lo, hi = projected.min(axis=1), projected.max(axis=1)
    # A near-plane cut can expand beyond the projection of positive-depth corners.
    lo[depth.min(axis=1) < NEAR], hi[depth.min(axis=1) < NEAR] = -np.inf, np.inf
    x0, x1 = np.searchsorted(self.u, lo[:, 0]), np.searchsorted(self.u, hi[:, 0], side="right")
    y0, y1 = np.searchsorted(self.v, lo[:, 1]), np.searchsorted(self.v, hi[:, 1], side="right")
    inside = (depth.max(axis=1) >= NEAR) & (x0 < x1) & (y0 < y1)
    targets = np.flatnonzero(inside & scene.pedestrian)
    visible = []
    rendered = hidden = partial = 0
    # Trace only pixels in pedestrian rectangles. For each target the union
    # of all closer occluders is computed per ray, without area double counts.
    offset = np.einsum("ni,nij->nj", -centers, axes)
    for i in targets:
      x, y = x0[i], y0[i]
      z = intersect(self.u[x:x1[i]], self.v[y:y1[i]], axes[i], offset[i], scene.radius[i])
      mask = np.isfinite(z)
      area = int(mask.sum())
      if not area:
        continue
      rendered += 1
      nearer = inside & (depth.min(axis=1) <= depth[i].max()) & (x1 > x) & (x0 < x1[i]) & (y1 > y) & (y0 < y1[i])
      nearer[i] = False
      for j in np.flatnonzero(nearer):
        a, b = max(x, x0[j]), min(x1[i], x1[j])
        c, d = max(y, y0[j]), min(y1[i], y1[j])
        view = np.s_[c-y:d-y, a-x:b-x]
        if mask[view].any():
          other = intersect(self.u[a:b], self.v[c:d], axes[j], offset[j], scene.radius[j])
          mask[view] &= z[view] < other
      count = int(mask.sum())
      partial += int(0 < count < area)
      if not count or count < area*min_fraction:
        hidden += 1
        continue
      rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
      low, high = self.y[y+rows[0]], self.y[y+rows[-1]+1]
      if high-low >= min_height:
        visible.append((self.x[x+cols[0]], low, self.x[x+cols[-1]+1], high))
    return SensorFrame(np.asarray(sorted(visible), dtype=float).reshape(-1, 4), rendered, hidden, partial)


@dataclass(frozen=True)
class World:
  scene: moving_replay.Window
  actors: list[Actors]
  camera: Camera
  p2: np.ndarray


def worlds(directory, windows, step=2):
  keys = sorted({k for k, _, _ in windows})
  data = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=keys)
  by_key = {k: frames(directory, k, data[k]) for k in keys}
  for k, start, end in windows:
    seq, sample = data[k], SAMPLES[k]
    scene = moving_replay.window(k, start, end, seq.people, motions[k])
    yield World(scene, by_key[k][start:end+1], Camera(seq.p2, sample.width, sample.height, step), seq.p2)
