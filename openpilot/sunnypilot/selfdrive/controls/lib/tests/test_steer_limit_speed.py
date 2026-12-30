"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

from opendbc.car import structs
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import MARGIN, MAX_JERK_DOWN, MAX_JERK_UP, MIN_ACCEL, MIN_SPEED, NO_LIMIT, PARAM, \
                                                                          STEER_LIMIT_LAT_ACCEL, SteerLimitSpeed

T_IDXS = np.array(ModelConstants.T_IDXS)


def model_for(v_ego: float, curvature_at):
  """The model's plan at constant speed over a road whose curvature is a function of distance."""
  model = log.ModelDataV2()
  x = v_ego * T_IDXS
  model.position.x = x.tolist()
  model.velocity.x = np.full(len(x), v_ego).tolist()
  model.orientationRate.z = (v_ego * np.array([curvature_at(d) for d in x])).tolist()
  return model


def constant(radius: float):
  return lambda d: 1 / radius


def curve_after(distance: float, radius: float):
  return lambda d: 1 / radius if d >= distance else 0.0


class TestSteerLimitSpeed(OpenpilotTestCase):
  def setup_method(self):
    self.CP = CarInterface.get_non_essential_params(CAR.TOYOTA_COROLLA_TSS2)
    self.limit = SteerLimitSpeed(self.CP)

  def holdable_speed(self, radius: float) -> float:
    v = 15.0
    for _ in range(5):
      v = float(np.sqrt(self.limit.max_lat_accel(v) * radius))
    return v

  def test_straight_road_never_limits(self):
    for v_ego in (0.0, 10.0, 25.0, 40.0):
      assert self.limit.update(model_for(v_ego, lambda d: 0.0), v_ego, 1.0) == NO_LIMIT
      assert not self.limit.active

  def test_gentle_curve_never_limits(self):
    # 0.8 m/s^2 of lateral acceleration, far inside what the steering holds
    for v_ego in (10.0, 20.0, 30.0):
      accel = self.limit.update(model_for(v_ego, constant(v_ego ** 2 / 0.8)), v_ego, 0.5)
      assert not self.limit.active, (v_ego, accel)

  def test_other_cars_untouched(self):
    for car_model in (CAR.TOYOTA_RAV4_TSS2, CAR.TOYOTA_PRIUS):
      limit = SteerLimitSpeed(CarInterface.get_non_essential_params(car_model))
      assert limit.update(model_for(25.0, constant(40.0)), 25.0, 0.0) == NO_LIMIT
      assert not limit.active

    CP = CarInterface.get_non_essential_params(CAR.TOYOTA_COROLLA_TSS2)
    CP.steerControlType = structs.CarParams.SteerControlType.angle
    assert not SteerLimitSpeed(CP).update(model_for(25.0, constant(40.0)), 25.0, 0.0) < NO_LIMIT

  def test_slows_for_a_curve_ahead(self):
    v_ego = 25.0
    model = model_for(v_ego, curve_after(120.0, 60.0))
    accels = [self.limit.update(model, v_ego, 0.0) for _ in range(100)]
    assert self.limit.active
    assert accels[-1] < -0.5
    # braking builds up from the plan's current target, it never steps in
    steps = np.diff([0.0] + accels)
    assert steps.min() >= -MAX_JERK_DOWN * DT_MDL - 1e-6
    # constant deceleration to the speed the steering holds, at the place the curve starts
    v_max = self.holdable_speed(60.0)
    assert abs(accels[-1] - (v_max ** 2 - v_ego ** 2) / (2 * 120.0)) < 0.25

  def test_braking_is_bounded(self):
    # a hairpin right in front of the car at speed: asks for the most it is allowed to, not more
    model = model_for(30.0, curve_after(20.0, 15.0))
    accels = [self.limit.update(model, 30.0, 0.0) for _ in range(200)]
    assert min(accels) == MIN_ACCEL

  def test_holds_the_speed_the_steering_can(self):
    radius = 80.0
    v_max = self.holdable_speed(radius)
    _bp, val = STEER_LIMIT_LAT_ACCEL["TOYOTA_COROLLA_TSS2"]
    assert v_max ** 2 / radius <= MARGIN * max(val) + 1e-6

    # at that speed inside the curve there is nothing to slow for, and nothing to gain
    accel = self.limit.update(model_for(v_max, constant(radius)), v_max, 0.0)
    assert self.limit.active and abs(accel) < 0.05
    # faster than that it brakes, slower it lets the car speed back up
    self.limit.reset()
    assert [self.limit.update(model_for(v_max + 2.0, constant(radius)), v_max + 2.0, 0.0) for _ in range(40)][-1] < -0.3
    self.limit.reset()
    assert self.limit.update(model_for(v_max - 2.0, constant(radius)), v_max - 2.0, 1.0) > 0.3

  def test_lets_go_gently(self):
    v_ego = 22.0
    for _ in range(100):
      accel = self.limit.update(model_for(v_ego, curve_after(60.0, 60.0)), v_ego, self.limit.accel if self.limit.active else 0.0)
    assert accel < -1.0
    # the curve is gone from one frame to the next: the limit rises at a bounded rate until it no longer binds
    released = self.limit.update(model_for(v_ego, constant(2000.0)), v_ego, accel)
    assert released <= accel + MAX_JERK_UP * DT_MDL + 1e-6 or released == NO_LIMIT

  def test_does_not_hold_the_car_below_min_speed(self):
    assert self.limit.update(model_for(MIN_SPEED - 0.5, constant(4.0)), MIN_SPEED - 0.5, 1.0) == NO_LIMIT
    # a curve tighter than the car can turn never asks for less than MIN_SPEED
    accel = [self.limit.update(model_for(MIN_SPEED, constant(2.0)), MIN_SPEED, 0.0) for _ in range(40)][-1]
    assert abs(accel) < 1e-6

  def test_toggle(self):
    params = Params()
    model = model_for(25.0, curve_after(80.0, 60.0))

    params.put_bool(PARAM, False, block=True)
    limit = SteerLimitSpeed(self.CP)
    assert all(limit.update(model, 25.0, 0.0) == NO_LIMIT for _ in range(20))
    assert not limit.active

    params.put_bool(PARAM, True, block=True)
    limit = SteerLimitSpeed(self.CP)
    assert [limit.update(model, 25.0, 0.0) for _ in range(40)][-1] < 0
    assert limit.active

  def test_bad_model_output(self):
    assert self.limit.update(log.ModelDataV2(), 20.0, 0.0) == NO_LIMIT
    model = model_for(20.0, constant(50.0))
    model.velocity.x = [20.0] * 5
    assert self.limit.update(model, 20.0, 0.0) == NO_LIMIT
