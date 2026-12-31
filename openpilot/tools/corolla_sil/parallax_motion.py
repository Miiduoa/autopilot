"""Causal association of stereo surface peaks. No semantic detections or actor labels."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import parallax_grid as pg, pixel_depth as pd

HISTORY = 6
WIDTH = 1.2
HORIZON = 2.


def peaks(grid):
  """Pick a maximum then suppress neighbours within 40 cm across and 75 cm in depth."""
  if (grid.shape != (len(pg.X), len(pd.Z)) or not np.isfinite(grid).all() or (grid < 0.).any()):
    raise ValueError("Invalid surface grid")
  i, j = np.nonzero(grid >= pd.MIN_AREA)
  order = np.argsort(-grid[i, j], kind="stable")
  keep = []
  while len(order):
    k = order[0]
    keep.append(k)
    order = order[(abs(i[order]-i[k]) > 4) | (abs(j[order]-j[k]) > 3)]
  return np.column_stack((pg.X[i[keep]], np.full(len(keep), .45), pd.Z[j[keep]]))


def associate(cost):
  """Greedy one-to-one assignment. Infinite costs are forbidden."""
  ii, jj = np.nonzero(np.isfinite(cost))
  used, pairs = set(), {}
  for k in np.argsort(cost[ii, jj], kind="stable"):
    i, j = int(ii[k]), int(jj[k])
    if i not in used and j not in pairs:
      pairs[j] = i
      used.add(i)
  return pairs


@dataclass(frozen=True)
class Tracks:
  ids: np.ndarray
  xyz: np.ndarray
  velocity: np.ndarray  # m/s, zero until a fit is accepted
  size: np.ndarray

  def local(self, pose):
    rotation = pose[:3, :3]
    return Tracks(self.ids, (self.xyz-pose[:3, 3]) @ rotation, self.velocity @ rotation, self.size)

  def entering(self, horizon=HORIZON):
    """Return indices and points on the corridor edge. Depth deliberately held at last observation."""
    x, vx = self.xyz[:, 0], self.velocity[:, 0]
    use = (abs(x) > WIDTH) & (-np.sign(x)*vx >= .45) & (abs(x)-WIDTH <= horizon*abs(vx))
    i = np.flatnonzero(use)
    return i, np.column_stack((np.sign(x[i])*WIDTH, self.xyz[i, 2]))


class Tracker:
  """Up to six observations in the last six frames, with one missing frame allowed per link."""
  def __init__(self):
    self.t = self.next_id = 0
    self.live = {}  # ID -> (times, xyz, velocity)

  def step(self, grid, pose):
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.array_equal(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5, rtol=0) or np.linalg.det(pose) < 0.):
      raise ValueError("Invalid camera pose")
    t = self.t
    camera = peaks(grid)
    xyz = camera @ pose[:3, :3].T + pose[:3, 3]
    velocity, size = np.zeros_like(xyz), np.ones(len(xyz), dtype=int)
    self.live = {k: v for k, v in self.live.items() if t-v[0][-1] <= 2}
    keys = list(self.live)
    ids = np.empty(len(xyz), dtype=int)
    pairs = {}
    if keys and len(camera):
      dt = np.array([t-a[-1] for a, _, _ in self.live.values()])[:, None]
      old = np.array([p[-1] for _, p, _ in self.live.values()])
      predicted = old + .1*dt*np.array([v for _, _, v in self.live.values()])
      previous = (predicted-pose[:3, 3]) @ pose[:3, :3]
      dx, _, dz = np.moveaxis(previous[:, None]-camera, 2, 0)
      depth = np.maximum(.75, camera[:, 2]*.09)
      cost = (dx/(.25+.18*dt))**2 + (dz/depth)**2
      pairs = associate(np.where(cost <= 1., cost+.15*(dt-1), np.inf))

    for j, point in enumerate(xyz):
      if j in pairs:
        key = keys[pairs[j]]
        a, p, _ = self.live[key]
        keep = a > t-HISTORY
        times, locations = np.append(a[keep], t), np.vstack((p[keep], point))
        size[j] = len(times)
        if len(times) >= 4:
          seconds = .1*(times-times.mean())
          offsets = locations-locations.mean(axis=0)
          v = seconds @ offsets/(seconds @ seconds)
          error = (offsets-seconds[:, None]*v) @ pose[:3, 0]
          if abs(error).max() <= .18 and np.linalg.norm(v) <= 3.5:
            velocity[j] = v
      else:
        key = self.next_id
        self.next_id += 1
        times, locations = np.array([t]), point[None]
      self.live[key] = times, locations, velocity[j]
      ids[j] = key
    self.t += 1
    return Tracks(ids, xyz, velocity, size)
