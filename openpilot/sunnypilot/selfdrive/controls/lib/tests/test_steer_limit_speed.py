"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import time

import numpy as np

from opendbc.car import structs
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR
from openpilot.cereal import log, messaging
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.card import convert_to_capnp
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.system.manager.process_config import managed_processes
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import MARGIN, MAX_JERK_DOWN, MAX_JERK_UP, MIN_ACCEL, MIN_SCALE, MIN_SPEED, \
                                                                          NO_LIMIT, PARAM, STEER_LIMIT_LAT_ACCEL, SteerLimitSpeed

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


def learned(factor: float, friction: float, valid: bool = True, use_params: bool = True):
  """what torqued publishes: the fleet's numbers until it has learned the steering of this car, then what it learned"""
  return log.LateralTorqueParameters(valid=valid, useParams=use_params, latAccelFactorFiltered=factor, frictionCoefficientFiltered=friction)


class TestLearnedSteering(OpenpilotTestCase):
  """The table is the fleet's. A car whose steering was learned to be weaker gets a lower limit, nothing else changes."""
  RADIUS = 80.0

  def setup_method(self):
    self.CP = CarInterface.get_non_essential_params(CAR.TOYOTA_COROLLA_TSS2)
    self.limit = SteerLimitSpeed(self.CP)
    self.factor = self.CP.lateralTuning.torque.latAccelFactor
    self.friction = self.CP.lateralTuning.torque.friction

  def holdable_speed(self) -> float:
    v = 15.0
    for _ in range(5):
      v = float(np.sqrt(self.limit.max_lat_accel(v) * self.RADIUS))
    return v

  def test_fleet_numbers_are_what_the_controller_starts_from(self):
    assert abs(self.limit.fleet_authority - (self.factor - self.friction)) < 1e-6 and self.limit.fleet_authority > 1.0
    assert self.limit.scale == 1.0

  def test_same_as_the_fleet_changes_nothing(self):
    before = self.holdable_speed()
    self.limit.set_learned_steering(learned(self.factor, self.friction))
    assert self.limit.scale == 1.0 and self.holdable_speed() == before

  def test_weaker_steering_lowers_the_limit_by_what_it_lacks(self):
    before = self.holdable_speed()
    self.limit.set_learned_steering(learned(0.8 * self.factor, 1.5 * self.friction))
    expected = (0.8 * self.factor - 1.5 * self.friction) / (self.factor - self.friction)
    assert abs(self.limit.scale - expected) < 1e-6 and MIN_SCALE < expected < 0.8
    # lateral acceleration goes with the square of speed
    assert abs(self.holdable_speed() / before - np.sqrt(expected)) < 0.02

  def test_weaker_steering_brakes_earlier_for_the_same_curve(self):
    # 50 km/h, a 110 m curve 60 m ahead: the fleet's steering just about holds it, steering 20% weaker does not
    model = model_for(14.0, curve_after(60.0, 110.0))
    fleet = [self.limit.update(model, 14.0, 0.0) for _ in range(40)][-1]
    self.limit.reset()
    self.limit.set_learned_steering(learned(0.8 * self.factor, self.friction))
    weak = [self.limit.update(model, 14.0, 0.0) for _ in range(40)][-1]
    assert -0.3 < fleet < 0.0 and weak < fleet - 0.2

  def test_stronger_steering_does_not_raise_the_limit(self):
    self.limit.set_learned_steering(learned(1.3 * self.factor, 0.5 * self.friction))
    assert self.limit.scale == 1.0

  def test_never_lower_than_torqued_itself_would_accept(self):
    self.limit.set_learned_steering(learned(0.3 * self.factor, self.friction))
    assert self.limit.scale == MIN_SCALE

  def test_ignored_when_the_controller_does_not_use_it_either(self):
    # controlsd only steers by torqued's numbers when useParams is set
    self.limit.set_learned_steering(learned(0.8 * self.factor, self.friction, use_params=False))
    assert self.limit.scale == 1.0

  def test_nonsense_is_ignored(self):
    for factor, friction in ((float('nan'), self.friction), (self.factor, float('inf')), (0.0, 0.0), (-1.0, self.friction)):
      self.limit.set_learned_steering(learned(factor, friction))
      assert self.limit.scale == 1.0
    # an empty message is what a subscriber holds before torqued has sent anything
    self.limit.set_learned_steering(log.LateralTorqueParameters())
    assert self.limit.scale == 1.0

  def test_follows_the_controller_between_drives(self):
    # at the start of a drive torqued sends what it learned on earlier ones, not yet marked valid for this drive.
    # controlsd steers by it from the first message, so the limit does too
    self.limit.set_learned_steering(learned(0.8 * self.factor, self.friction, valid=False))
    scale = self.limit.scale
    assert scale < 1.0
    self.limit.reset()      # leaving a curve does not forget the car
    assert self.limit.scale == scale
    # and when torqued later learns the steering is as strong as the fleet's, the limit goes back
    self.limit.set_learned_steering(learned(self.factor, self.friction))
    assert self.limit.scale == 1.0

  def test_cars_without_a_table_are_untouched(self):
    limit = SteerLimitSpeed(CarInterface.get_non_essential_params(CAR.TOYOTA_RAV4_TSS2))
    limit.set_learned_steering(learned(1.0, 0.5))
    assert limit.scale == 1.0 and limit.fleet_authority == 0.0


class TestPlannerdPassesItOn(OpenpilotTestCase):
  """plannerd is where torqued's message meets the limit. It must not make the plan depend on torqued being alive."""
  def test_plannerd_hands_the_message_to_the_limit(self, mocker):
    from openpilot.selfdrive.controls import plannerd

    class Done(Exception):
      pass

    class FakeSM:
      def __init__(self, services, poll=None, ignore_alive=(), ignore_avg_freq=(), ignore_valid=()):
        self.data = {s: log.LateralTorqueParameters(valid=True, useParams=True) if s == 'lateralTorqueParameters' else mocker.Mock()
                     for s in services}
        self.ignored = [ignore_alive, ignore_avg_freq, ignore_valid]
        self.updated = dict.fromkeys(services, False)
        self.updated['lateralTorqueParameters'] = True
        self.loops = 0
        made.append(self)

      def __getitem__(self, service):
        return self.data[service]

      def update(self, timeout=None):
        self.loops += 1
        if self.loops > 2:
          raise Done

    made: list[FakeSM] = []
    planner = mocker.Mock()
    mocker.patch.object(plannerd.messaging, "SubMaster", FakeSM)
    mocker.patch.object(plannerd.messaging, "PubMaster", mocker.Mock())
    mocker.patch.object(plannerd.messaging, "log_from_bytes", mocker.Mock())
    mocker.patch.object(plannerd, "config_realtime_process", mocker.Mock())
    mocker.patch.object(plannerd, "LongitudinalPlanner", mocker.Mock(return_value=planner))
    mocker.patch.object(plannerd, "Params", mocker.Mock())
    with self.assertRaises(Done):
      plannerd.main()

    sm = made[0]
    assert all('lateralTorqueParameters' in ignored for ignored in sm.ignored)
    assert planner.steer_limit_speed.set_learned_steering.call_count == 2
    planner.steer_limit_speed.set_learned_steering.assert_called_with(sm['lateralTorqueParameters'])


class TestPlannerdProcess(OpenpilotTestCase):
  """The real plannerd, as its own process, fed over real messaging: 50 km/h in a 110 m curve, engaged."""
  V, RADIUS = 14.0, 110.0
  PUBS = ('carControl', 'carState', 'controlsState', 'radarState', 'modelV2', 'selfdriveState', 'vehicleParameters', 'lateralTorqueParameters')

  def setup_method(self):
    self.CP = CarInterface.get_non_essential_params(CAR.TOYOTA_COROLLA_TSS2)
    params = Params()
    params.put("CarParams", self.CP.to_bytes(), block=True)
    params.put("CarParamsSP", convert_to_capnp(CarInterface.get_non_essential_params_sp(self.CP, CAR.TOYOTA_COROLLA_TSS2)).to_bytes(), block=True)
    params.put_bool(PARAM, True)

  def model(self, frame: int):
    msg = messaging.new_message('modelV2')
    m = msg.modelV2
    m.frameId = frame
    m.position.x, m.position.t = (self.V * T_IDXS).tolist(), T_IDXS.tolist()
    m.velocity.x, m.velocity.t = np.full(len(T_IDXS), self.V).tolist(), T_IDXS.tolist()
    m.acceleration.x, m.acceleration.t = np.zeros(len(T_IDXS)).tolist(), T_IDXS.tolist()
    m.orientationRate.z, m.orientationRate.t = np.full(len(T_IDXS), self.V / self.RADIUS).tolist(), T_IDXS.tolist()
    n = len(ModelConstants.LEAD_T_IDXS)
    for j, lead in enumerate(m.init('leadsV3', len(ModelConstants.LEAD_T_OFFSETS))):
      lead.prob, lead.probTime, lead.t = 0.0, ModelConstants.LEAD_T_OFFSETS[j], ModelConstants.LEAD_T_IDXS
      lead.x = lead.y = lead.v = lead.a = [0.0] * n
      lead.xStd = lead.yStd = lead.vStd = lead.aStd = [1.0] * n
    return msg

  def planned_accel(self, torque, seconds: float = 3.0) -> float:
    pm = messaging.PubMaster(list(self.PUBS))
    sock = messaging.sub_sock('longitudinalPlan', conflate=False, timeout=100)
    plans: list[float] = []
    managed_processes['plannerd'].start()
    try:
      frame, t_end = 0, time.monotonic() + 30.0
      while len(plans) < seconds / DT_MDL and time.monotonic() < t_end:    # counted in plans, however long plannerd takes to start
        cs = messaging.new_message('carState')
        cs.carState.vEgo = cs.carState.vEgoCluster = self.V
        cs.carState.vCruise = cs.carState.vCruiseCluster = 60.0
        cs.carState.cruiseState.enabled = cs.carState.cruiseState.available = True
        pm.send('carState', cs)
        cc = messaging.new_message('carControl')
        cc.carControl.enabled = cc.carControl.longActive = True
        pm.send('carControl', cc)
        ctl = messaging.new_message('controlsState')
        ctl.controlsState.longControlState = 'pid'      # engaged. While this is off the planner starts over every frame
        pm.send('controlsState', ctl)
        ss = messaging.new_message('selfdriveState')
        ss.selfdriveState.enabled = True
        pm.send('selfdriveState', ss)
        pm.send('radarState', messaging.new_message('radarState'))
        pm.send('vehicleParameters', messaging.new_message('vehicleParameters'))
        if torque is not None:
          tp = messaging.new_message('lateralTorqueParameters')
          tp.lateralTorqueParameters = torque
          pm.send('lateralTorqueParameters', tp)
        pm.send('modelV2', self.model(frame))
        frame += 1
        time.sleep(DT_MDL)
        plans += [m.longitudinalPlan.aTarget for m in messaging.drain_sock(sock)]
    finally:
      managed_processes['plannerd'].stop()
    assert len(plans) >= seconds / DT_MDL, f"plannerd sent {len(plans)} plans"
    return float(np.mean(plans[-10:]))

  def test_learned_steering_reaches_the_plan(self):
    factor, friction = self.CP.lateralTuning.torque.latAccelFactor, self.CP.lateralTuning.torque.friction
    without = self.planned_accel(None)
    fleet = self.planned_accel(learned(factor, friction))
    weak = self.planned_accel(learned(0.8 * factor, 1.5 * friction))
    # the fleet's steering holds this curve at just under this speed: it eases off, the same with or without torqued
    assert -0.5 < fleet < 0.0 and abs(fleet - without) < 0.02
    # steering a fifth weaker does not hold it: the planner brakes
    assert weak < fleet - 0.5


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
