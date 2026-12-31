"""Offline rear-axle replay against an independent synthetic junction path.

The longitudinal trace fixes travel; pitch, tire slip, actuator slew and
steering feedback are absent. Positive yaw is left. This module has no I/O.
"""
import math
from dataclasses import dataclass

import numpy as np

from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import STEER_LIMIT_LAT_ACCEL
from openpilot.tools.corolla_sil.route_turns import LANE_WIDTH, VEHICLE_WIDTH, path
from openpilot.tools.corolla_sil.sim import CAR_LENGTH

Curve = tuple[list[float], list[float]]
TAIL = .95
EXIT_STRAIGHT = 10.
REFERENCE_STEP = .15  # m; straight segments need no subdivision
# Sample both sides at the tail, rear axle, body midpoint and nose, plus
# the middle of each bumper. Positions are relative to the rear axle.
BODY = np.array([x + 1j * y for x in (-TAIL, 0., CAR_LENGTH / 2 - TAIL, CAR_LENGTH - TAIL)
                 for y in (-VEHICLE_WIDTH / 2, VEHICLE_WIDTH / 2)] + [-TAIL, CAR_LENGTH - TAIL])


@dataclass(frozen=True)
class PathResult:
  margin_m: float
  end_yaw_deg: float
  exited: bool


def _reference(curve: Curve) -> np.ndarray:
  # Integrate in station, independent of stops or of the route actually
  # selected. Preserve all positive ramp knots, including the exact exit.
  knots = np.array([0., *(s for s in curve[0] if s > 0.)])
  k = np.interp(knots, *curve)
  pieces = []
  for i, length in enumerate(np.diff(knots)):
    n = math.ceil(length / REFERENCE_STEP) if k[i] or k[i+1] else 1
    pieces.append(np.linspace(knots[i], knots[i+1], n, endpoint=False))
  station = np.concatenate([*pieces, knots[-1:]])
  ds = np.diff(station)
  rear, heading = path(ds, np.interp(station[:-1] + ds / 2, *curve))
  # Cover body overhang even when the replay ends before the intended turn.
  extension = knots[-1] + EXIT_STRAIGHT + CAR_LENGTH
  return np.r_[-CAR_LENGTH + 0j, rear, rear[-1] + extension * heading[-1]]


def _margin(reference: np.ndarray, rear: np.ndarray, heading: np.ndarray) -> float:
  # Exact projection onto each polyline segment, with fixed-size batches.
  # A coarse pass gives a lower bound on the maximum body deviation.
  # Upper bounds from any one nearby segment can then rule out most points.
  points = (rear[:, None] + heading[:, None] * BODY).ravel()
  vec = np.diff(reference)
  inv = 1. / vec

  def distances(p, index):
    relative = p - reference[:-1][index]
    fraction = np.clip((relative * inv[index]).real, 0., 1.)
    return np.abs(relative - fraction * vec[index])

  # Project onto the chord direction to pick a candidate. Even for a wrong
  # turn this is only a bound; all possible maxima get a full projection.
  axis = np.conj(reference[-1] - reference[0])
  along = (reference * axis).real
  index = np.searchsorted(along, (points * axis).real).clip(1, len(vec)) - 1
  upper = distances(points, index)
  order = np.argsort(-upper)
  worst = 0.
  for start in range(0, len(order), 128):
    batch = order[start:start+128]
    batch = batch[upper[batch] > worst]
    if not batch.size:
      break
    worst = max(worst, float(distances(points[batch, None], slice(None)).min(axis=1).max()))
  return LANE_WIDTH / 2 - worst


def evaluate_path(t: np.ndarray, x: np.ndarray, v: np.ndarray, curve: Curve, reference_curve: Curve,
                  fingerprint: str, delay: float, preview: float) -> PathResult:
  """Replay delayed, speed-limited curvature over 100 Hz samples.

  exited means the rear axle traveled the reference exit station + 10 m,
  irrespective of its heading or whether it stayed inside the intended lane.
  """
  if (t.ndim != 1 or not len(t) or t.shape != x.shape or x.shape != v.shape or x[0] != 0. or
      not np.isfinite([t, x, v]).all() or np.any(np.diff(t) <= 0.) or np.any(np.diff(x) < 0.) or np.any(v < 0.)):
    raise ValueError("Expected finite, forward-only aligned samples starting at station zero")
  if not (0. <= delay < math.inf and 0. <= preview < math.inf):
    raise ValueError("Invalid delay or preview")
  for s, k in (curve, reference_curve):
    if len(s) < 2 or len(s) != len(k) or not np.isfinite([s, k]).all() or np.any(np.diff(s) <= 0.) or s[-1] <= 0.:
      raise ValueError("Expected increasing curve stations with finite curvature")

  end = reference_curve[0][-1] + EXIT_STRAIGHT
  # Omit zero-distance intervals from geometry only. Look up delayed
  # requests on the original time axis so pauses still consume delay.
  i = np.flatnonzero((x[:-1] < end) & (np.diff(x) > 0.))
  ds = np.minimum(x[i+1], end) - x[i]
  mid = t[i] + .5 * (t[i+1] - t[i]) * ds / (x[i+1] - x[i])
  speed = np.interp(mid, t, v)
  accel = np.interp(speed, *STEER_LIMIT_LAT_ACCEL[fingerprint])
  limit = np.divide(accel, speed**2, out=np.full_like(speed, np.inf), where=speed > 0.)
  request_t = mid - delay
  predicted = np.interp(request_t, t, x) + preview * np.interp(request_t, t, v)
  curvature = np.clip(np.interp(predicted, *curve), -limit, limit)
  rear, heading = path(ds, curvature)
  return PathResult(_margin(_reference(reference_curve), rear, heading),
                    math.degrees(float(ds @ curvature)), bool(x[-1] >= end))
