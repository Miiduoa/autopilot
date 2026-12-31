"""Pixel rounding sensitivity of the synthetic straight-path replay. Desktop only."""
from dataclasses import dataclass, replace

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast, edge_support, view_camera, view_stream

TARGET = "c13_279_nominal_5"


def bounds(points, p2, pitch):
  """Lateral interval if each detected edge can move by up to half a sampling cell.

  The 1.70 m height and rectified camera are held fixed. Center pixel and
  box height depend on disjoint edges, so extremal X is attained at a corner.
  This covers a rounding hypothesis only, not real visibility or size error.
  """
  if (type(pitch) is not int or pitch not in (1, 2) or points.ndim != 2 or points.shape[1] != 5
      or p2.shape != (3, 4) or not np.isfinite(p2).all() or not np.isfinite(points).all() or
      not np.array_equal(p2[2, :3], [0., 0., 1.]) or p2[0, 1] or p2[1, 0] or p2[0, 0] <= 0. or p2[1, 1] <= 0.):
    raise ValueError("Expected rectified projections and a known pixel pitch")
  z = points[:, 4]+p2[2, 3]
  if np.any(z <= 0.):
    raise ValueError("Expected detections in front of camera")
  h = 1.70*p2[1, 1]/z
  if np.any(h <= pitch):
    raise ValueError("Insufficient height for the rounding experiment")
  center = (p2[0, 2]*p2[2, 3]-p2[0, 3])/p2[0, 0]
  dx = z*(pitch/2)/p2[0, 0]
  x = points[:, 2]-center
  low = np.minimum((x-dx)*h/(h+pitch), (x-dx)*h/(h-pitch))
  high = np.maximum((x+dx)*h/(h+pitch), (x+dx)*h/(h-pitch))
  return center+low, center+high


@dataclass(frozen=True)
class Envelope:
  """Add an alert if the present X interval intersects the existing band."""
  pitch: int

  def __call__(self, captures, motion, p2, *, start):
    poses = motion.integrated
    if start != 0 or not np.all(poses[:, :3, :3] == np.eye(3)) or np.any(poses[:, :2, 3]):
      raise ValueError("Only virtual straight motion is supported")
    check = edge_support.predict(captures, motion, p2, start)
    left, right = bounds(captures, p2, self.pitch)
    intersects = (left <= crossing_forecast.BAND) & (right >= -crossing_forecast.BAND)
    return replace(check, selected=check.selected | intersects)


def camera(world, pitch):
  sample = view_camera.SAMPLES[world.scene.key]
  return view_camera.Camera(world.p2, sample.width, sample.height, pitch)


def run(case, pitch, envelope):
  world = replace(case.world, camera=camera(case.world, pitch))
  forecast = Envelope(pitch) if envelope else edge_support.predict
  return view_stream.run(world, view_stream.Profile(True, 40), case.plant, case.delay, forecast=forecast)

def trace(case, trials):
  """Trace every box from the first three captures. No label match, no later pose."""
  if case.name != TARGET:
    return []
  rows = []
  for name, (stream, (_, _, log)) in trials.items():
    cloud = np.concatenate(stream.points[:3])
    motion = view_stream.motion(stream.poses[:3])
    check = edge_support.predict(cloud, motion, stream.world.p2, start=0)
    p = check.base.reference
    left, right = bounds(cloud, stream.world.p2, 2 if name in ("live40", "env2") else 1)
    pitch = {"env1": 1, "env2": 2}.get(name)
    selected = check.selected if pitch is None else Envelope(pitch)(cloud, motion, stream.world.p2, start=0).selected
    for f in range(3):
      selected_z = np.sort(p.z[(cloud[:, 0] == f) & selected])
      np.testing.assert_allclose(selected_z, stream.reports[f], atol=1e-9, rtol=0.)
    for i, box in enumerate(np.concatenate([frame.boxes for frame in stream.images[:3]])):
      f = int(cloud[i, 0])
      line = log[(f+stream.delay)*2].line
      rows.append({"profile": name, "frame": stream.world.scene.start+f, "track": int(cloud[i, 1]),
                   "u": float((box[0]+box[2])*.5), "height": int(box[3]-box[1]),
                   "x_m": float(p.x[i]), "lower_m": float(left[i]), "upper_m": float(right[i]),
                   "vx": float(p.vx[i]), "depth_m": float(p.z[i]), "original": p.original[i],
                   "taller": check.taller[i], "shorter": check.shorter[i], "selected": selected[i],
                   "receipt_s": (f+stream.delay)/10., "line_at_receipt_m": line})
  return rows
