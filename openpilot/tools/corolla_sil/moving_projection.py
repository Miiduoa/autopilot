"""Desktop-only KITTI replay of delayed observations into a moving reference camera.

Rows are [capture frame, anonymous track, X, Y, Z], one current measurement
per ID. No labels or future frames are used for the projection or extrapolation.
"""
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil.kitti_motion import DT, Motion, transforms
from openpilot.tools.corolla_sil.kitti_occupancy import LAG, in_band
from openpilot.tools.corolla_sil.kitti_range import locate


@dataclass(frozen=True)
class Prediction:
  method: str
  index: np.ndarray  # indices into the capture array
  frame: np.ndarray  # evaluation frame, in [0,N)
  xz: np.ndarray     # camera XYZ reduced to lateral and forward position
  selected: np.ndarray


def points(p2: np.ndarray, detections: list[np.ndarray]) -> np.ndarray:
  """Backproject box bottom centers, assuming 1.70 m height. Preserve original row order."""
  rows = []
  _, fy, cy, ty = p2[1]
  for i, obs in enumerate(detections):
    if obs.ndim != 2 or obs.shape[1] != 6 or not np.isfinite(obs).all():
      raise ValueError("Expected finite, tracked detections")
    x, z = locate(p2, obs[:, 1:5], 1.70, "fixed").T
    y = (obs[:, 4] * (z + p2[2, 3]) - cy * z - ty) / fy
    rows.append(np.column_stack((np.full(len(obs), i), obs[:, 0], x, y, z)))
  if not rows:
    raise ValueError("Missing timeline")
  result = np.concatenate(rows)
  if not np.isfinite(result).all():
    raise ValueError("Nonphysical projection")
  return result


def apply(transform: np.ndarray, xyz: np.ndarray) -> np.ndarray:
  return np.einsum("nij,nj->ni", transform[:, :3, :3], xyz) + transform[:, :3, 3]


def track_velocity(frames: np.ndarray, tracks: np.ndarray, world: np.ndarray) -> np.ndarray:
  """Independent three- to six-sample regressions, reset at each gap or ID change."""
  last: dict[int, list[int]] = {}
  result = np.zeros_like(world)
  for i, (t, track) in enumerate(zip(frames, tracks, strict=True)):
    history = last.setdefault(int(track), [])
    if history and frames[history[-1]] != t - 1:
      history.clear()
    history.append(i)
    if len(history) > 6:
      history.pop(0)
    if len(history) >= 3:
      w = np.arange(len(history)) - (len(history) - 1) / 2.
      result[i] = (w @ world[history]) / (DT * (w @ w))
  return result


def capture_ids(captures: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
  """Validate an ordered single-camera stream and return the frame and track indices."""
  if (captures.ndim != 2 or captures.shape[1] != 5 or not np.isfinite(captures).all() or
      np.any(captures[:, :2] != np.floor(captures[:, :2])) or np.any(captures[:, 1] < 1) or np.any(captures[:, 4] <= 0.) or
      np.any((captures[:, 0] < 0) | (captures[:, 0] >= n)) or np.any(np.diff(captures[:, 0]) < 0.) or
      len(np.unique(captures[:, :2], axis=0)) != len(captures)):
    raise ValueError("Expected unique active tracks, ordered frames and finite points in front of camera")
  return captures[:, 0].astype(int), captures[:, 1].astype(int)


def predictions(captures: np.ndarray, motion: Motion) -> list[Prediction]:
  n = len(motion.speed)
  frames, tracks = capture_ids(captures, n)
  xyz = captures[:, 2:]
  xz = xyz[:, [0, 2]]
  now = Prediction("now", np.arange(len(frames)), frames, xz, in_band(xz))
  index = np.flatnonzero(frames + LAG < n)
  origin = frames[index]
  target = origin + LAG
  outputs = [now, Prediction("stale", index, target, xz[index], now.selected[index])]
  for method in ("gps", "integrated"):
    moved = apply(transforms(motion, method, LAG)[target], xyz[index])[:, [0, 2]]
    outputs.append(Prediction(method, index, target, moved, in_band(moved)))

  # At each target frame only poses up to that frame and detections through
  # its latest delivered capture are available. Only predict lateral motion.
  world = apply(motion.integrated[origin], xyz[index])
  velocity = track_velocity(origin, tracks[index], world)
  rotation = np.linalg.inv(motion.integrated[target])[:, 0, :3]
  lateral = np.einsum("ni,ni->n", rotation, velocity)
  integrated = outputs[-1]
  projected = integrated.xz.copy()
  projected[:, 0] += np.clip(lateral, -2.5, 2.5) * (LAG * DT)
  hits = in_band(projected)
  outputs.append(Prediction("trend", index, target, projected, hits))
  # The 0.5 m cap on the shift precludes a full jump across a 2.4 m band.
  outputs.append(Prediction("either", index, target, projected, hits | integrated.selected))
  return outputs


def anticipate(forecasts: list[Prediction]) -> list[Prediction]:
  """Post-hoc sensitivity to a 35 m horizon and 1.5 s of additional lateral travel.

  Compare warnings against the same present 20 m band, so even an accurate
  early prediction can count as extra. Keep the current position estimate
  in both outputs. No longitudinal extrapolation or occlusion recovery.
  """
  by_name = {p.method: p for p in forecasts}
  target = by_name["trend"]
  start = by_name["integrated"]
  if not np.array_equal(target.index, start.index) or not np.array_equal(target.frame, start.frame):
    raise ValueError("Inconsistent forecast timeline")
  x, z = start.xz.T
  now = target.xz[:, 0]
  future = now + 1.5 * (now - x) / (DT * LAG)
  region = (z > 0.) & (z <= 35.)
  far = region & ((np.abs(x) <= 1.20) | (np.abs(now) <= 1.20))
  # Test the entire lateral segment, including paths ending beyond the opposite side.
  cross = region & (np.minimum(x, future) <= 1.20) & (np.maximum(x, future) >= -1.20)
  return [Prediction("far", target.index, target.frame, target.xz, far),
          Prediction("cross", target.index, target.frame, target.xz, cross)]
