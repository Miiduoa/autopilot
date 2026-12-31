"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import os

import numpy as np

from opendbc.car import structs
from opendbc.car.interfaces import ACCEL_MAX
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL

# Lateral acceleration the EPS holds at its torque limit, by speed. Measured on real cars as the median
# lateral acceleration while the steering command sat above 90% of the limit (see tools/corolla_sim).
# Past this the wheel stops turning in and the car runs wide, whatever the model asks for.
STEER_LIMIT_LAT_ACCEL = {
  "TOYOTA_COROLLA_TSS2": ([5., 20., 27.], [1.82, 1.87, 3.1]),
}

PARAM = "SteerLimitSpeed"
PARAM_UPDATE_PERIOD = 3.0  # s

MARGIN = 0.9             # plan for 90% of the limit: torque is also needed for bank, wind and corrections
MIN_SCALE = 0.7          # torqued accepts a learned factor down to 30% below the fleet value, the limit follows it that far
COMFORT_LAT_ACCEL = 2.8  # same ceiling as CurveSpeed, never plan for more than this
MIN_ACCEL = -2.0         # m/s^2, the most this will brake for a curve
MAX_JERK_DOWN = 1.5      # m/s^3, how fast the braking builds
MAX_JERK_UP = 1.0        # m/s^3, how fast it lets go again
MIN_SPEED = 3.0          # m/s, never slows the car below this
SETTLE_TIME = 2.0        # s, how fast the car closes in on the speed the curves allow
MIN_DISTANCE = 10.0      # m
NO_LIMIT = 10.0          # m/s^2, returned when nothing ahead needs a lower speed


def get_limit(CP: structs.CarParams):
  if os.environ.get("COROLLA_TUNE") == "0":  # A/B comparison in simulation
    return None
  if CP.steerControlType != structs.CarParams.SteerControlType.torque:
    return None
  return STEER_LIMIT_LAT_ACCEL.get(CP.carFingerprint)


class SteerLimitSpeed:
  """Limits acceleration so the car reaches each curve ahead at a speed its steering can hold.

  For every point of the model's plan the curvature gives the fastest speed the EPS can still steer,
  and the distance to that point gives the constant acceleration that gets there at that speed.
  The lowest of those is the limit. On a straight road it is far above anything the planner asks for,
  in a curve it falls to zero as the car reaches the speed the steering can hold.
  """
  def __init__(self, CP: structs.CarParams, dt: float = DT_MDL):
    self.limit = get_limit(CP)
    self.dt = dt
    # what the fleet gets out of full steering torque, by the numbers the lateral controller starts from
    self.fleet_authority = 0.0
    if self.limit is not None and CP.lateralTuning.which() == 'torque':
      self.fleet_authority = CP.lateralTuning.torque.latAccelFactor - CP.lateralTuning.torque.friction
    self.scale = 1.0
    self.params = Params()
    self.frame = -1
    self.enabled = True
    self.accel = NO_LIMIT
    self.active = False

  def reset(self) -> None:
    self.accel = NO_LIMIT
    self.active = False

  def set_learned_steering(self, torque_params) -> None:
    """torqued learns how much lateral acceleration this car gets out of its steering torque, and the lateral controller
    steers by it. The table above is the fleet's: a car that gets less out of the same torque holds less in a curve too,
    so the limit comes down with it. A car that gets more keeps the fleet's limit, this only ever lowers it.
    These are the numbers controlsd hands to the lateral controller, taken under the same condition: until torqued has
    learned something they are the fleet's, afterwards they are what it learned, on this drive or on earlier ones."""
    if self.fleet_authority <= 0.0 or not torque_params.useParams:
      return
    factor, friction = torque_params.latAccelFactorFiltered, torque_params.frictionCoefficientFiltered
    if np.isfinite(factor) and np.isfinite(friction) and factor > 0.0:
      self.scale = float(np.clip((factor - friction) / self.fleet_authority, MIN_SCALE, 1.0))

  def max_lat_accel(self, v):
    bp, val = self.limit
    return np.minimum(MARGIN * self.scale * np.interp(v, bp, val), COMFORT_LAT_ACCEL)

  def update(self, model, v_ego: float, a_target_prev: float) -> float:
    if self.limit is None:
      return NO_LIMIT
    self.frame += 1
    if self.frame % int(PARAM_UPDATE_PERIOD / self.dt) == 0:
      self.enabled = bool(self.params.get(PARAM, return_default=True))

    x = np.asarray(model.position.x)
    v_plan = np.asarray(model.velocity.x)
    yaw_rate = np.asarray(model.orientationRate.z)
    if not self.enabled or v_ego < MIN_SPEED or len(x) == 0 or not (len(x) == len(v_plan) == len(yaw_rate)):
      self.reset()
      return NO_LIMIT

    curvature = np.abs(yaw_rate) / np.maximum(v_plan, MIN_SPEED)
    # the limit depends on speed, two passes settle it
    v_max = np.full(len(x), v_ego)
    for _ in range(2):
      v_max = np.sqrt(self.max_lat_accel(v_max) / np.maximum(curvature, 1e-6))
    v_max = np.maximum(v_max, MIN_SPEED)

    # speed has to come off by the time the car is there, so braking counts the distance to the point.
    # room to go faster is used up over SETTLE_TIME, wherever on the plan the curve that sets it is
    settle = max(v_ego * SETTLE_TIME, MIN_DISTANCE)
    distance = np.where(v_max < v_ego, np.maximum(x, settle), settle)
    accel = float(np.clip(np.min((v_max ** 2 - v_ego ** 2) / (2 * distance)), MIN_ACCEL, NO_LIMIT))
    if accel >= ACCEL_MAX:
      self.reset()
      return NO_LIMIT

    # build up from where the plan is now, and once this is what holds the car back let go gently too
    was_limiting = self.active and self.accel <= a_target_prev + 1e-3
    accel = max(accel, min(self.accel, a_target_prev) - MAX_JERK_DOWN * self.dt)
    if was_limiting:
      accel = min(accel, self.accel + MAX_JERK_UP * self.dt)
    self.accel = accel
    self.active = True
    return self.accel
