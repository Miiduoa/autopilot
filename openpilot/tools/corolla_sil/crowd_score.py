"""Offline continuous contact oracle for a straight simulated car and annotated pedestrians.

Positions are in a shared fixed camera frame (right X, forward Z). Interpolation
is for scoring only. Each pedestrian exists only on its labelled intervals.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
  from openpilot.tools.corolla_sil.sim import Result

# Limits on (person X - car centre X, person Z - bumper Z) for touching rectangles.
# The car extends 4.63 m behind its front. Each pedestrian is a 0.60 m square.
LOW = np.array([-(.90 + .30), -(4.63 + .30)])
HIGH = np.array([.90 + .30, .30])
EPS = 1e-10


def _first_contact(gt: np.ndarray, front: np.ndarray, lateral: float) -> tuple[float | None, tuple[int, ...], str | None]:
  if not len(gt):
    return None, (), None
  points = gt[np.lexsort((gt[:, 0], gt[:, 1]))][:, [0, 1, 6, 8]]
  frame, ids = points[:, 0], points[:, 1]
  if (not np.isfinite(points).all() or np.any(points[:, :2] < 0.) or np.any(points[:, :2] != np.floor(points[:, :2])) or
      np.any(frame > (len(front) - 1) // 10) or np.any((np.diff(ids) == 0) & (np.diff(frame) == 0))):
    raise ValueError("Expected unique nonnegative frame and ID pairs in the replay and finite X,Z")

  # One row per label. No next adjacent label means a zero-duration point,
  # including the last sample of a track and any isolated label.
  consecutive = np.r_[(np.diff(ids) == 0) & (np.diff(frame) == 1), False]
  ticks = 10 * frame.astype(int)[:, None] + consecutive[:, None] * np.arange(11)
  xz = points[:, 2:]
  delta = xz[np.arange(len(xz)) + consecutive] - xz
  relative = xz[:, None, :] + delta[:, None, :] * (np.arange(11) / 10.)[:, None]
  relative[:, :, 0] -= lateral
  relative[:, :, 1] -= front[ticks]

  # Intersect both spatial slabs and the closed time interval of each ego tick.
  start = relative[:, :-1]
  step = np.diff(relative, axis=1)
  moving = step != 0.
  outside = ~moving & ((start < LOW - EPS) | (start > HIGH + EPS))
  a = np.divide(LOW - start, step, where=moving, out=np.full_like(start, -np.inf))
  b = np.divide(HIGH - start, step, where=moving, out=np.full_like(start, np.inf))
  enter = np.maximum(0., np.minimum(a, b).max(axis=2))
  leave = np.minimum(1., np.maximum(a, b).min(axis=2))
  rows, cols = np.nonzero(~outside.any(axis=2) & (enter <= leave + EPS))
  if not len(rows):
    return None, (), None

  fraction = np.minimum(enter[rows, cols], 1.)
  times = (ticks[rows, cols] + fraction) / 100.
  earliest = float(times.min())
  # Sorting by ID above also gives a deterministic representative for a tie.
  tied = np.flatnonzero(times <= earliest + EPS)
  actors = tuple(map(int, np.unique(ids[rows[tied]])))
  j = tied[0]
  contact = start[rows[j], cols[j]] + step[rows[j], cols[j]] * fraction[j]
  side, longitudinal = (np.abs(contact - LOW) <= EPS) | (np.abs(contact - HIGH) <= EPS)
  if longitudinal:
    kind = "corner" if side else "front" if contact[1] > 0. else "rear"
  else:
    kind = "side" if side else "overlap"
  return earliest, actors, kind


def score(gt: np.ndarray, result: Result, offset: float, lateral: float = 0.) -> dict:
  """Score 10 Hz Sequence.people against a 100 Hz replay, both starting at zero.

  The final tick coincides with the final image. Stop and restart are sampled,
  impact speed and travel are interpolated. Ties report the lowest ID's contact
  type and preserve all tied IDs. A stop at zero time counts as a stop.
  """
  t = result.t
  front = result.cols["x"] - offset
  speed, accel = result.cols["v_true"], result.cols["a_true"]
  if (gt.ndim != 2 or gt.shape[1] < 9 or not np.isfinite(lateral) or t.ndim != 1 or not len(t) or (len(t) - 1) % 10 or
      not np.allclose(t, np.arange(len(t)) / 100., rtol=0., atol=EPS) or
      any(v.shape != t.shape or not np.isfinite(v).all() for v in (front, speed, accel))):
    raise ValueError("Expected pedestrian rows and finite 100 Hz replay ending at a camera frame")

  hit, actors, kind = _first_contact(gt, front, lateral)
  end = float(t[-1]) if hit is None else hit
  keep = t <= end + EPS
  end_front = float(np.interp(end, t, front))
  stops = np.flatnonzero(keep & (speed == 0.))
  starts = np.flatnonzero(keep[1:] & (speed[:-1] == 0.) & (speed[1:] > 0.)) + 1
  terminal = None if hit is not None or end < .5 else bool(np.all(speed[-51:] == 0.))
  return {
    "contact": hit is not None, "contact_s": hit, "contact_id": actors[0] if actors else None,
    "contact_ids": "+".join(map(str, actors)) or None, "contact_type": kind,
    "impact_kph": 3.6 * float(np.interp(end, t, speed)) if hit is not None else None,
    "stop_s": float(t[stops[0]]) if stops.size else None, "stop_front_m": float(front[stops[0]]) if stops.size else None,
    "restart_s": float(t[starts[0]]) if starts.size else None, "restarts": int(starts.size),
    "terminal_stop": terminal, "peak_decel": float((-accel[keep & (speed > .3)]).max(initial=0.)),
    "advanced_m": end_front - float(front[0]), "end_front": end_front, "end_s": end,
  }
