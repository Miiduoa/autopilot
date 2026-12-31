"""Offline flat-road stopping envelope for a recorded virtual Corolla trajectory."""
import math

import numpy as np

from openpilot.tools.corolla_sil import sim
from openpilot.tools.corolla_sil.plant import ACCEL_MIN
from openpilot.tools.corolla_sil.recovery_distance import DT, PLANTS


def optimistic(result: sim.Result, plant: str, tick: int) -> np.ndarray:
  """Camera displacement if the fastest modeled brake response began at the first possible tick.

  Keep the original 100 Hz positions through tick + input delay, inclusive.
  Then assume the negative steady limit and shortest time constant on level
  ground, without a pedal override, command scheduling or controller latency.
  This is a diagnostic bound, not an achievable control policy. No bumper
  offset is applied. Stop at the original horizon even if still moving.
  """
  if not isinstance(plant, str) or plant not in PLANTS:
    raise ValueError("Unknown plant")
  p = PLANTS[plant]
  limit = ACCEL_MIN * p.gain
  if (not all(map(math.isfinite, (p.brake_delay, p.brake_tau, p.gas_tau, limit))) or p.brake_delay != p.gas_delay
      or not DT <= p.brake_tau <= p.gas_tau or limit >= 0.):
    raise ValueError("Incompatible flat-road response")
  delay = round(p.brake_delay / DT)
  if delay < 0 or not math.isclose(p.brake_delay, delay * DT):
    raise ValueError("Expected a nonnegative whole-tick delay")

  try:
    t = result.t
    x, v, a = (result.cols[name] for name in ("x", "v_true", "a_true"))
  except (AttributeError, KeyError, TypeError) as exc:
    raise ValueError("Missing virtual trajectory") from exc
  if (any(not isinstance(y, np.ndarray) or y.ndim != 1 or y.dtype.kind not in "iuf" or y.shape != t.shape or
          not np.isfinite(y).all() for y in (t, x, v, a)) or not np.allclose(np.diff(t), DT, rtol=0., atol=1e-10)
      or np.any(x[1:] < x[:-1]) or np.any((v < 0.) | (v > 60.)) or np.any(a < limit)):
    raise ValueError("Expected finite 100 Hz forward motion under the flat-road envelope")
  if isinstance(tick, bool) or not isinstance(tick, (int, np.integer)) or not 0 <= tick < len(t):
    raise ValueError("Tick outside trajectory")

  curve = x.astype(float, copy=True)
  pending = min(int(tick) + delay, len(t) - 1)
  speed, acceleration = float(v[pending]), float(a[pending])
  for i in range(pending + 1, len(t)):
    if speed == 0.:
      curve[i:] = curve[i - 1]
      break
    acceleration += DT / p.brake_tau * (limit - acceleration)
    following = max(0., speed + acceleration * DT)
    curve[i] = curve[i - 1] + .5 * (speed + following) * DT
    speed = following
  return curve
