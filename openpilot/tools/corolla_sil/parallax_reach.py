"""Desktop near-side audit. The reach screen uses anonymous peaks only. Pair and score afterwards."""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil.parallax_motion import Tracks
from openpilot.tools.corolla_sil import parallax_evidence as pe, parallax_grid as pg, parallax_misses as pm, pixel_depth as pd

SPEEDS = (1., 1.5, 2., 2.5)
AXES = ("moving", "integrated", "gps")
HORIZON = 20
WIDTH = 1.2
EPS = 1e-10


def reachable(x, z, speed, ticks=HORIZON):
  """At least one possible lateral entry within the horizon from a current near peak."""
  if speed not in SPEEDS or not 0 <= ticks <= HORIZON or not np.isfinite(x).all() or not np.isfinite(z).all():
    raise ValueError("Invalid probe")
  return (z > 0.) & (z < 8.) & (abs(x) <= WIDTH + speed*(ticks/10.) + EPS)


@dataclass(frozen=True)
class Capture:
  local: Tracks
  plus: np.ndarray
  alarm: bool
  reach: np.ndarray


def capture(grids, poses):
  """Immutable acquisition order. The original monitor is an independent comparison, not a filter."""
  predictor = pm.Predictor()
  for grid, pose in zip(grids, poses, strict=True):
    frame = predictor.step(grid, pose)
    alarm = bool((grid[pg.MIDDLE] >= pd.MIN_AREA).any() or frame.plus.any())
    x, _, z = frame.local.xyz.T
    yield Capture(frame.local, frame.plus, alarm, np.array([reachable(x, z, speed) for speed in SPEEDS]))


@dataclass(frozen=True)
class Peak:
  x: float
  z: float
  plus: bool
  reaches: tuple


def match(shot, truth):
  """Truth is used for retrospective attribution, never to generate a warning."""
  result = {}
  for j, i in pe.pair(shot.local, truth).items():
    x, _, z = shot.local.xyz[i]
    result[int(truth[j, 1])] = Peak(float(x), float(z), bool(shot.plus[i]), tuple(bool(v) for v in shot.reach[:, i]))
  return result


def transform(points, poses=None):
  """Future recorded positions, as observed or expressed in the first exposure's camera frame."""
  if points.ndim != 2 or points.shape[1] != 3 or not 1 <= len(points) <= HORIZON+1 or not np.isfinite(points).all():
    raise ValueError("Expected finite XYZ positions")
  if poses is None:
    return points.copy()
  if poses.shape != (len(points), 4, 4) or not np.isfinite(poses).all():
    raise ValueError("One pose per sample required")
  relative = np.linalg.inv(poses[0]) @ poses
  result = np.einsum("tij,tj->ti", relative[:, :3], np.column_stack((points, np.ones(len(points)))))
  result[0] = points[0]  # no transform on the anchor itself
  return result


def first_entry(path):
  """Positive tick offset, 0 if observed outside for the full horizon, -1 if right censored."""
  x, _, z = path.T
  if abs(x[0]) <= WIDTH or not 0. < z[0] < 8.:
    raise ValueError("Expected a near-side start")
  entry = np.flatnonzero((abs(x) <= WIDTH) & (z > 0.) & (z < 8.))
  return int(entry[0]) if entry.size else 0 if len(path) == HORIZON+1 else -1


@dataclass(frozen=True)
class Start:
  seq: int
  pid: int
  t: int
  slow: bool
  image: bool
  blind: bool
  occlusion: int
  peak: Peak | None
  alarm: bool | None
  path: np.ndarray
  entry: int
  pose_error: np.ndarray

  def inward(self, ticks):
    return (abs(self.path[0, 0])-np.sign(self.path[0, 0])*self.path[ticks, 0])*10./ticks

  def required(self):
    if self.entry <= 0:
      raise ValueError("Need a recorded entry")
    return (abs(self.path[0, 0])-WIDTH)*10./self.entry


def score_sequence(seq, labels, motion, windows, shots):
  """Same anchor set on all three axes. Continue until the end of the ID even if it leaves the side band."""
  rows = {axis: [] for axis in AXES}
  assigned = {}
  if shots is not None:
    if len(shots) != labels.frames:
      raise ValueError("Incomplete image stream")
    for t, shot in enumerate(shots):
      if t:
        assigned[t] = match(shot, labels.people[labels.people[:, 0] == t])
  seen = set()
  for w in windows:
    pid = int(w["id"])
    track = labels.people[labels.people[:, 1] == pid]
    if not len(track) or (np.diff(track[:, 0]) != 1).any() or seq != int(w["seq"]):
      raise ValueError("Discontinuous reference")
    for j, t in enumerate(range(int(w["start"]), int(w["end"])+1)):
      i = t-int(track[0, 0])
      if not 0 <= i < len(track) or (t, pid) in seen:
        raise ValueError("Overlapping or unlabelled anchor")
      seen.add((t, pid))
      future = track[i:i+HORIZON+1, 6:9]
      spans = slice(t, t+len(future))
      peak = assigned.get(t, {}).get(pid)
      alarm = shots[t].alarm if shots is not None and t else None
      code = "-" if alarm is None else "0" if peak is None else "2" if peak.plus else "1"
      if code != w["peak"][j] or ("-" if alarm is None else str(int(alarm))) != w["alarm"][j]:
        raise ValueError("Source comparison changed")
      blind = w["stage"][j] != "V" and w["dense"][j] != "V"
      for axis in AXES:
        poses = None if axis == "moving" else getattr(motion, axis)[spans]
        path = transform(future, poses)
        rows[axis].append(Start(seq, pid, t, bool(motion.speed[t] < .1), alarm is not None, blind, int(track[i, 10]),
                                peak, alarm, path, first_entry(path), motion.posacc[spans]))
  expected = {(int(p[0]), int(p[1])) for p in labels.people if 0 < p[8] < 8. and abs(p[6]) > WIDTH}
  if seen != expected:
    raise ValueError("Incomplete near-side evidence")
  return rows
