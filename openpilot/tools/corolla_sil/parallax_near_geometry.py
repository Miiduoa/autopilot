"""Projection bounds and binocular visibility of a flat plane behind opaque objects. Desktop audit only."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_stereo, parallax_clear as pc, parallax_near as near, pixel_depth as pd

GROUND = 1.7
SAMPLES = (("hidden", 0., 3.5, .6), ("close", 0., 2.5, 1.7), ("middle", 0., 4.5, 1.7),
           ("side", 1.2, 4.5, 1.7), ("far", 0., 7., 1.7))


def project(matrix, points):
  p = points @ matrix[:, :3].T + matrix[:, 3]
  if np.any(p[..., 2] <= 0.):
    raise ValueError("Projection behind the camera")
  return p[..., :2]/p[..., 2:]


def origin(matrix):
  return np.linalg.solve(matrix[:, :3], -matrix[:, 3])


def boundary(p, y, bottom=near.BOTTOM, grade=0.):
  """Y = y + grade*Z. Intersect with last row of usable pixel centres."""
  width = bottom-p[1, 2]-p[1, 1]*grade
  if width <= 0.:
    raise ValueError("No positive intersection below the horizon")
  return float((p[1, 1]*y + p[1, 3] - p[2, 3]*bottom)/width)


def disparity(left, right, x, z):
  point = np.array([x, 0., z])
  return float(project(left, point)[0]-project(right, point)[0])


def nearest(left, right, x):
  """Find where the point's disparity reaches 71 px at half resolution."""
  a, b = 1., 10.
  if not disparity(left, right, x, a) > 142. > disparity(left, right, x, b):
    raise ValueError("Maximum disparity outside the bracket")
  for _ in range(50):
    z = (a+b)*.5
    if disparity(left, right, x, z) > 142.:
      a = z
    else:
      b = z
  return b


def geometry(key, left, right):
  canvas = pd.LEFT[key]
  raw = canvas.height-1
  roots = [nearest(left, right, x) for x in (-1.2, 0., 1.2)]
  field = [project(left, np.array([x, 0., 2.5]))[0] for x in (-1.2, 1.2)]
  return {"seq": key, "height": canvas.height, "disp_2p5": disparity(left, right, 0., 2.5), "z_center": roots[1],
          "z_best": min(roots), "z_worst": max(roots), "u_min": float(min(field)), "u_max": float(max(field)),
          "y_at_2p5": (near.BOTTOM*(2.5+left[2, 3])-2.5*left[1, 2]-left[1, 3])/left[1, 1],
          "band_min": boundary(left, 1.35), "band_max": boundary(left, 2.05), "ground_l": boundary(left, GROUND),
          "ground_r": boundary(right, GROUND), "raw_ground": max(boundary(m, GROUND, raw) for m in (left, right)),
          "up_5": max(boundary(m, GROUND, grade=-.05) for m in (left, right)),
          "down_5": max(boundary(m, GROUND, grade=.05) for m in (left, right))}


def plane(left, right):
  """Every usable half-size left pixel ray intersected with Y=1.7 m, projected to both images."""
  u, v = np.meshgrid(2*np.arange(72, 560)+96.5, 2*np.arange(136)+98.5)
  rays = np.column_stack((u.ravel(), v.ravel(), np.ones(u.size))) @ np.linalg.inv(left[:, :3]).T
  rays = rays[rays[:, 1] > 1e-9]
  center = origin(left)
  points = center + rays*((GROUND-center[1])/rays[:, 1:2])
  x, _, z = points.T
  points = points[(z >= 2.5) & (z < 8.) & (x >= -1.2) & (x < 1.2)]
  a, b = project(left, points), project(right, points)
  d = a[:, 0]-b[:, 0]
  return points[(d >= 16.) & (d <= 142.) & (b[:, 0] >= 96.5) & (b[:, 0] <= 1214.5) & (b[:, 1] >= 98.5) & (b[:, 1] <= near.BOTTOM)]


def blocked(camera, points, low, high):
  """Closed ray segments intersecting a closed box along all three axes at the same parameter."""
  if np.any(low >= high) or points.ndim != 2 or points.shape[1] != 3:
    raise ValueError("Invalid opaque box or rays")
  delta = points-camera
  parallel = delta == 0.
  outside = parallel & ((camera < low) | (camera > high))
  a = np.divide(low-camera, delta, where=~parallel, out=np.full_like(delta, -np.inf, dtype=float))
  b = np.divide(high-camera, delta, where=~parallel, out=np.full_like(delta, np.inf, dtype=float))
  entry = np.maximum(0., np.minimum(a, b).max(axis=1))
  leave = np.minimum(1., np.maximum(a, b).min(axis=1))
  return ~outside.any(axis=1) & (entry <= leave)


def shadows(key, left, right):
  floor = plane(left, right)
  for name, x, z, height in SAMPLES:
    low = np.array([x-.3, GROUND-height, z-.3])
    high = np.array([x+.3, GROUND, z+.3])
    corners = np.array(list(product(*zip(low, high, strict=True))))
    top = min(float(project(m, corners)[:, 1].min()) for m in (left, right))
    a, b = (blocked(origin(m), floor, low, high) for m in (left, right))
    remaining = floor[~(a | b)]
    yield {"seq": key, "case": name, "top_v": top, "front_disp": disparity(left, right, x, z-.3),
           "rays": len(floor), "left_block": int(a.sum()), "right_block": int(b.sum()), "either_block": int((a | b).sum()),
           "floor_cells": int(near.cells(*floor.T)["low"], 16).bit_count(), "remaining_cells": int(near.cells(*remaining.T)["low"], 16).bit_count()}


def panels(key, left, right):
  """Ideal fronto-parallel vertical surface. Perfect continuous disparity where both cameras can see it."""
  u, v = np.meshgrid(2*np.arange(72, 560)+96.5, 2*np.arange(136)+98.5)
  rays = np.column_stack((u.ravel(), v.ravel(), np.ones(u.size))) @ np.linalg.inv(left[:, :3]).T
  center = origin(left)
  for z in (2.5, 2.7, 2.75, 2.9, 3., 4., 5., 7.):
    points = center + rays*((z-center[2])/rays[:, 2:3])
    points = points[(abs(points[:, 0]) <= .3) & (points[:, 1] >= 0.) & (points[:, 1] <= GROUND)]
    a, b = project(left, points), project(right, points)
    d = a[:, 0]-b[:, 0]
    pair = (b[:, 0] >= 96.5) & (b[:, 0] <= 1214.5) & (b[:, 1] >= 98.5) & (b[:, 1] <= near.BOTTOM)
    keep = pair & (d >= 16.) & (d <= 142.)
    area = pd.support(*points[keep].T, left[0, 0]*left[1, 1]/4.)
    yield {"seq": key, "z": z, "both": int(pair.sum()), "searchable": int(keep.sum()),
           "min_band_area": float(area.max()), "surface": int(area.max() >= pd.MIN_AREA)}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("directory", type=Path)
  cli.add_argument("--out", type=Path, required=True)
  args = cli.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  limits, shadow, panel = [], [], []
  for key in pd.LEFT:
    left, right = camera_stereo.projections(args.directory/"data_tracking_calib.zip", key)
    limits.append(geometry(key, left, right))
    shadow.extend(shadows(key, left, right))
    panel.extend(panels(key, left, right))
  for name, data in (("geometry", limits), ("shadows", shadow), ("panels", panel)):
    pc.write(args.out/f"parallax_near_{name}.csv", [{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in data])


if __name__ == "__main__":
  main()
