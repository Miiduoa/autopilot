"""Constant-depth diagnostic for supplemental tracks. Anonymous, recorded observations only."""
from dataclasses import dataclass, replace

import numpy as np

from openpilot.tools.corolla_sil import crossing_forecast, factor_plane, focus_pair, moving_projection


@dataclass(frozen=True)
class Check:
  keep: np.ndarray
  slope: np.ndarray
  median: np.ndarray
  span: np.ndarray
  forecast: crossing_forecast.Forecast


def check(stream, motion, p2, start=None) -> Check:
  """Ask if a possible entry survives replacing the preceding sample depths with the latest one."""
  pred = crossing_forecast.forecast(stream.points, motion, start)
  origin = np.linalg.solve(p2[:, :3], -p2[:, 3])
  poses = motion.integrated
  transform = poses[stream.frames]
  points = moving_projection.apply(transform, stream.points[:, 2:])
  cameras = moving_projection.apply(transform, np.broadcast_to(origin, points.shape))
  inverse = np.linalg.inv(poses)
  size = len(points)
  keep = np.ones(size, dtype=bool)
  slope, median, span = np.full((3, size), np.nan)
  for i, history in enumerate(crossing_forecast.histories(stream.frames, stream.tracks)):
    if len(history) < 3 or (start is not None and stream.frames[i] < start):
      continue
    axis = inverse[stream.frames[i] if start is None else start]
    local = np.broadcast_to(axis, (len(history), 4, 4))
    q = moving_projection.apply(local, points[list(history)])
    c = moving_projection.apply(local, cameras[list(history)])
    span[i] = np.ptp(q[:, 2])
    fit = factor_plane.speeds(q, c)
    if fit is None:
      continue
    slope[i], median[i] = fit
    keep[i] = all(crossing_forecast.crosses(pred.x[i], v, crossing_forecast.EXTENDED) for v in fit)
  return Check(keep, slope, median, span, pred)


def alternatives(a, b, flags, keep, start, end, delay, *, split=False):
  """Keep the primary completely unchanged. The split separately tests the earliest supplemental track."""
  if keep.dtype != bool or keep.shape != flags.confirmed.shape:
    raise ValueError("Expected one check per supplemental detection")
  masks = {"prior": np.zeros_like(keep), "confirmed": flags.confirmed, "plane": flags.confirmed & keep}
  if split:
    indices = np.flatnonzero(flags.confirmed & (b.frames >= start) & (b.frames + delay <= end))
    first = b.tracks == b.tracks[indices[0]]
    masks.update(first=first & flags.confirmed, rest=~first & flags.confirmed)
  plans = {}
  for name, mask in masks.items():
    selected = replace(flags, confirmed=mask)
    plans[name] = focus_pair.schedules(a, b, selected, start, end, delay)["confirmed"]
  return plans, masks
