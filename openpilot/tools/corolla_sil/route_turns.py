"""Offline 90-degree turn benchmark for synthetic routes.

The real longitudinal loop sees perfect curvature ahead. Its distance trace is
replayed as rear-axle travel in a kinematic bicycle model with no steering
feedback. Compare ideal tracking with delayed, acceleration-limited curvature.
The optional preview assumes a known synthetic route and extrapolates station
at constant speed for the configured steering delay. Actual delay may differ.
This omits route selection, vision, tire slip, actuator slew and obstacle checks.
Lane margins sample the two sides of each axle, omitting body overhang.
"""
import math
import os
import sys
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from openpilot.common.hardware import PC
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import PARAM, STEER_LIMIT_LAT_ACCEL
from openpilot.tools.corolla_sil.plant import NOMINAL, PESSIMISTIC, PlantParams
from openpilot.tools.corolla_sil.scenarios import KPH, bend
from openpilot.tools.corolla_sil.sim import ClosedLoop, Scenario

LANE_WIDTH = 3.5  # m, assumed
VEHICLE_WIDTH = 1.8  # m, assumed
APPROACH = 150.  # m
RAMP = 5.  # m of linear curvature transition on each side of the arc
EXTRA_DELAY = 0.2  # s, hypothetical additional lag


@dataclass(frozen=True)
class TurnResult:
  entry_kph: float  # at the beginning of the constant-radius section
  delay_s: float
  ideal_margin: float  # minimum lane clearance in meters, negative when outside
  limited_margin: float
  delayed_margin: float
  stress_margin: float
  preview_zero_margin: float
  preview_delayed_margin: float
  preview_stress_margin: float


def quarter_turn(radius: float, left: bool) -> tuple[list[float], list[float]]:
  # The two ramps together contribute the heading change of one full ramp length.
  length = math.pi * radius / 2 - RAMP
  if not math.isfinite(length) or length <= 0:
    raise ValueError("Radius must leave room for both curvature transitions")
  return bend(radius if left else -radius, start=APPROACH, ramp=RAMP, length=length)


def path(ds: np.ndarray, curvature: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Rear axle position (x + i*y) and unit heading at each station."""
  delta = ds * curvature
  yaw = np.r_[0., np.cumsum(delta)]
  chord = ds * np.sinc(delta / (2 * math.pi))
  return np.r_[0j, np.cumsum(chord * np.exp(1j * (yaw[1:] - delta / 2)))], np.exp(1j * yaw)


def lane_margin(reference: np.ndarray, rear: np.ndarray, heading: np.ndarray, wheelbase: float) -> float:
  # Nearest point on the reference polyline. Matching by distance traveled
  # would also count along-track error as lateral deviation.
  offsets = np.array([x + 1j * y for x in (0., wheelbase) for y in (-VEHICLE_WIDTH / 2, VEHICLE_WIDTH / 2)])
  points = (rear[:, None] + heading[:, None] * offsets).ravel()
  segments = np.diff(reference)
  worst = 0.
  for start in range(0, len(points), 128):
    relative = points[start:start + 128, None] - reference[:-1]
    fraction = np.clip((relative / segments).real, 0., 1.)
    distance = np.abs(relative - fraction * segments).min(axis=1)
    worst = max(worst, float(distance.max()))
  return LANE_WIDTH / 2 - worst


def simulate_turn(radius: float, left: bool, speed_limit: bool, plant: PlantParams = NOMINAL) -> TurnResult:
  if not PC:
    raise RuntimeError("Run this offline benchmark on a PC")
  curve = quarter_turn(radius, left)
  sc = Scenario("quarter turn", 28., v0=50 * KPH, set_speed_kph=50., curvature=curve)
  with TemporaryDirectory() as root, patch.dict(os.environ, PARAMS_ROOT=root, OPENPILOT_PREFIX="turn"):
    Params().put_bool(PARAM, speed_limit, block=True)
    loop = ClosedLoop(sc, plant=plant)
    result = loop.run()
  if result.blocked_tx or result.can_invalid or result.safety_invalid or result.disengagements or result.collided:
    raise RuntimeError(f"Invalid longitudinal simulation: {result.summary()}")
  if not np.all(result.cols["enabled"][result.t >= 1.]) or loop.planner.steer_limit_speed.enabled != speed_limit:
    raise RuntimeError("Unexpected cruise or curve limiter state")

  # Same evaluation interval on both runs, through 10 m of the exit straight.
  s, v = result.cols["x"], result.cols["v_true"]
  end = curve[0][-1] + 10.
  if not (s[-1] >= end and np.all(np.diff(s) > 0) and np.all(np.isfinite(v))):
    raise RuntimeError("Incomplete or invalid speed trace")
  section = slice(np.searchsorted(s, APPROACH - 5.), np.searchsorted(s, end) + 1)
  ds = np.diff(s[section])
  t = result.t[section][:-1] + np.diff(result.t[section]) / 2
  speed = np.interp(t, result.t, v)
  limit = np.interp(speed, *STEER_LIMIT_LAT_ACCEL[loop.CP.carFingerprint]) / speed**2

  def requested(delay, preview=0.):
    # Use only position and speed at the time the simulated request originated.
    station = np.interp(t - delay, result.t, s)
    predicted = station + preview * np.interp(t - delay, result.t, v)
    return np.interp(predicted, *curve)

  ideal, heading = path(ds, requested(0.))
  # Extend both tangent lines beyond the axle samples for distance projections.
  reference = np.r_[-10.+0j, ideal, ideal[-1] + 10 * heading[-1]]

  def constrained_margin(delay, preview=0.):
    actual = np.clip(requested(delay, preview), -limit, limit)
    return lane_margin(reference, *path(ds, actual), loop.CP.wheelbase)

  lag = loop.CP.steerActuatorDelay
  return TurnResult(float(np.interp(APPROACH + RAMP, s, v) / KPH), lag, lane_margin(reference, ideal, heading, loop.CP.wheelbase),
                    constrained_margin(0.), constrained_margin(lag), constrained_margin(lag + EXTRA_DELAY),
                    constrained_margin(0., lag), constrained_margin(lag, lag), constrained_margin(lag + EXTRA_DELAY, lag))


def main() -> None:
  print("Offline synthetic turns at 50 km/h approach. Negative margin = simulated lane departure.", file=sys.stderr)
  print("plant,turn,radius_m,curve_limiter,entry_kph,delay_s,ideal_m,limited_m,delayed_m,extra_200ms_m,preview_zero_m,preview_delayed_m,preview_extra_200ms_m")
  for name, vehicle in (("nominal", NOMINAL), ("slower", PESSIMISTIC)):
    for is_left, r in ((True, 18.), (False, 12.)):
      for enabled in (False, True):
        row = simulate_turn(r, is_left, enabled, vehicle)
        print(name, 'left' if is_left else 'right', f"{r:g}", enabled, f"{row.entry_kph:.2f}", f"{row.delay_s:.2f}",
              f"{row.ideal_margin:.3f}", f"{row.limited_margin:.3f}", f"{row.delayed_margin:.3f}", f"{row.stress_margin:.3f}",
              f"{row.preview_zero_margin:.3f}", f"{row.preview_delayed_margin:.3f}", f"{row.preview_stress_margin:.3f}", sep=",", flush=True)


if __name__ == "__main__":
  main()
