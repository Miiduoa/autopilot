import importlib.util
import math
import os
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR
from opendbc.safety.tests.libsafety import libsafety_py
from openpilot.common.parameterized import parameterized
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.tools.corolla_cil.car import STEER_MAX, STEER_NOMINAL, STEER_WEAK, SimulatedCorollaLat
from openpilot.tools.corolla_cil.scenarios import CASES, IN_LANE, Case, check, measure, outcome
from openpilot.tools.corolla_cil.sim import CAR_LENGTH, ENGAGE_AT, Actor, Result, Scenario, apply_device_defaults, run
from openpilot.tools.corolla_cil.world import LANE_WIDTH, Route, straight
from openpilot.tools.corolla_sil.simulated_car import Driver

MODEL = Path(__file__).parents[2] / "selfdrive/modeld/models/driving_tinygrad.pkl"


def steering_car(v: float, steer=STEER_NOMINAL) -> SimulatedCorollaLat:
  car = SimulatedCorollaLat(CarInterface.get_non_essential_params(CAR.TOYOTA_COROLLA_TSS2), v, driver=Driver(engage_at=0.0), steer_params=steer)
  car.steer_request = True
  return car


def drive(car: SimulatedCorollaLat, torque: float, seconds: float) -> None:
  for _ in range(int(seconds / DT_CTRL)):
    car.steer_torque_cmd = torque * STEER_MAX
    car.step()


class TestSteeringPlant(OpenpilotTestCase):
  def test_no_torque_goes_straight(self):
    car = steering_car(20.)
    drive(car, 0.0, 5.)
    assert car.y == 0.0 and car.heading == 0.0
    self.assertAlmostEqual(car.x, 100., delta=1.0)

  def test_torque_inside_the_friction_band_does_not_steer(self):
    car = steering_car(20.)
    drive(car, 0.9 * STEER_NOMINAL.friction / STEER_NOMINAL.lat_accel_factor, 3.)
    assert car.lat_accel == 0.0

  @parameterized.expand([(0.3,), (0.6,), (1.0,)])
  def test_steady_lateral_acceleration_is_what_opendbc_measured(self, torque):
    car = steering_car(20.)
    drive(car, torque, 4.)
    self.assertAlmostEqual(car.lat_accel, STEER_NOMINAL.lat_accel_factor * torque - STEER_NOMINAL.friction, delta=0.02)

  def test_positive_torque_turns_left_on_a_circle(self):
    car = steering_car(15.)
    drive(car, 0.5, 6.)
    assert car.curvature > 0 and car.y > 0 and car.heading > 0
    # a second car, started once the first has settled, has to come back to where it started after one full circle
    r = 1 / car.curvature
    car.x = car.y = car.heading = 0.0
    drive(car, 0.5, 2 * math.pi * r / car.plant.v)
    assert math.hypot(car.x, car.y) < 0.02 * r

  def test_left_and_right_are_symmetric(self):
    left, right = steering_car(20.), steering_car(20.)
    drive(left, 0.5, 4.)
    drive(right, -0.5, 4.)
    self.assertAlmostEqual(left.y, -right.y)
    self.assertAlmostEqual(left.heading, -right.heading)

  def test_response_is_delayed_and_lagged(self):
    car = steering_car(20.)
    drive(car, 0.8, STEER_NOMINAL.delay - DT_CTRL)
    assert car.lat_accel == 0.0
    drive(car, 0.8, 2.)
    final = car.lat_accel
    car = steering_car(20.)
    drive(car, 0.8, STEER_NOMINAL.delay + STEER_NOMINAL.tau)
    assert 0.45 * final < car.lat_accel < 0.75 * final

  def test_weak_steering_holds_less(self):
    nominal, weak = steering_car(20.), steering_car(20., STEER_WEAK)
    drive(nominal, 1.0, 4.)
    drive(weak, 1.0, 4.)
    assert weak.lat_accel < 0.8 * nominal.lat_accel

  def test_eps_ignores_torque_without_a_request_or_without_cruise(self):
    car = steering_car(20.)
    car.steer_request = False
    drive(car, 1.0, 2.)
    assert car.lat_accel == 0.0

    car = SimulatedCorollaLat(CarInterface.get_non_essential_params(CAR.TOYOTA_COROLLA_TSS2), 20., driver=Driver(engage_at=100.))
    car.steer_request = True
    drive(car, 1.0, 2.)
    assert car.lat_accel == 0.0

  def test_can_frames_carry_the_steering(self):
    car = steering_car(20.)
    drive(car, 0.5, 3.)
    CI = CarInterface(CarInterface.get_non_essential_params(CAR.TOYOTA_COROLLA_TSS2), CarInterface.get_non_essential_params_sp(
      CarInterface.get_non_essential_params(CAR.TOYOTA_COROLLA_TSS2), CAR.TOYOTA_COROLLA_TSS2))
    for i in range(20):
      CS, _ = CI.update([(int(i * 1e7), car.can_frames())])
    self.assertAlmostEqual(CS.steeringAngleDeg, car.steer_angle_deg, delta=0.1)
    assert CS.steeringAngleDeg > 0     # left is positive in openpilot too


class TestScenarios(OpenpilotTestCase):
  def test_names_are_unique_and_described(self):
    names = [c.scenario.name for c in CASES]
    assert len(names) == len(set(names))
    assert all(c.scenario.note for c in CASES)
    assert {c.group for c in CASES} == {"CORE", "OBSERVE"}

  def test_nothing_is_in_the_way_before_the_model_has_warmed_up(self):
    for c in CASES:
      sc = c.scenario
      for a in sc.actors:
        if a.start_gap is None and abs(a.d[1][0]) < 1.0:
          assert a.s0 - sc.s0 > sc.v0 * (ENGAGE_AT + 1.0), sc.name

  def test_actor_script(self):
    a = Actor("lead", "car", 50., speed=([0., 2., 4.], [10., 10., 0.]), d=([0., 2.], [3.5, 0.0]), start_gap=30.)
    assert a.state(5.) == (50., 3.5, 0.0, 0.0)     # waits for the car to come close
    a.t_start = 10.
    s, d, v, d_dot = a.state(11.)
    self.assertAlmostEqual(s, 60.)
    self.assertAlmostEqual(d, 1.75)
    self.assertAlmostEqual(d_dot, -1.75)
    self.assertEqual(v, 10.)
    s, d, v, _ = a.state(20.)
    self.assertAlmostEqual(s, 80.)
    self.assertEqual((d, v), (0.0, 0.0))


class FakeLane:
  """a straight MetaDrive lane, as much of it as Route uses: heading east, lateral coordinate grows to the right"""
  def __init__(self, x0: float, y0: float, length: float, index):
    self.x0, self.y0, self.length, self.index = x0, y0, length, index

  def position(self, lon, lat):
    return self.x0 + lon, self.y0 - lat

  def local_coordinates(self, p):
    return p[0] - self.x0, self.y0 - p[1]

  def heading_theta_at(self, lon):
    return 0.0


class FakeNetwork:
  """two roads in a row. On the second one the right lane starts 4 m further on, the way the outer lane of a curve
  is longer than the inner one"""
  def __init__(self):
    self.graph = {
      "a": {"b": [FakeLane(0., 0., 100., ("a", "b", 0)), FakeLane(0., -LANE_WIDTH, 104., ("a", "b", 1))]},
      "b": {"c": [FakeLane(100., 0., 50., ("b", "c", 0)), FakeLane(104., -LANE_WIDTH, 50., ("b", "c", 1))], "-b": {}},
    }


class TestRoute(OpenpilotTestCase):
  def setUp(self):
    super().setUp()
    net = FakeNetwork()
    self.route = Route(net, net.graph["a"]["b"][0])

  def test_each_lane_has_its_own_length(self):
    self.assertEqual(self.route.length, 150.)
    self.assertEqual(self.route.point(120., lane=0).x, 120.)
    self.assertEqual(self.route.point(120., lane=1).x, 120.)
    self.assertEqual(self.route.point(120., lane=1).y, -LANE_WIDTH)

  def test_position_along_the_road_does_not_jump_between_roads(self):
    s_hint, last = 90., None
    for x in np.arange(90., 115., 0.25):
      s, d = self.route.project(float(x), -LANE_WIDTH + 0.3, s_hint, lane=1)
      self.assertAlmostEqual(s, x)
      self.assertAlmostEqual(d, 0.3)
      if last is not None:
        self.assertAlmostEqual(s - last, 0.25)
      s_hint = last = s

  def test_left_is_positive(self):
    p = self.route.point(10., lane=1, d=1.0)
    self.assertAlmostEqual(p.y, -LANE_WIDTH + 1.0)
    self.assertAlmostEqual(self.route.project(p.x, p.y, 10., lane=1)[1], 1.0)
    self.assertAlmostEqual(self.route.project(p.x, p.y, 10., lane=0)[1], 1.0 - LANE_WIDTH)


class TestStockSafetySystems(OpenpilotTestCase):
  """Toyota's own pre-collision system is the only thing in this car built to brake for a person. This software must not
  be in its way: the camera's pre-collision frames have to reach the car through panda untouched."""
  PRE_COLLISION, PRE_COLLISION_2 = 0x283, 0x344
  LKA, LTA, ACC_CONTROL = 0x2E4, 0x191, 0x343

  def setUp(self):
    super().setUp()
    CP = CarInterface.get_params(CAR.TOYOTA_COROLLA_TSS2, {i: {} for i in range(8)}, [], False, False, docs=False)
    self.assertTrue(CP.openpilotLongitudinalControl)
    self.safety = libsafety_py.libsafety
    cfg = CP.safetyConfigs[-1]
    self.assertEqual(self.safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam), 0)
    self.safety.init_tests()

  def test_camera_pre_collision_frames_are_forwarded_to_the_car(self):
    for addr in (self.PRE_COLLISION, self.PRE_COLLISION_2):
      self.assertEqual(self.safety.safety_fwd_hook(2, addr), 0, hex(addr))

  def test_only_what_openpilot_replaces_is_held_back(self):
    for addr in (self.LKA, self.LTA, self.ACC_CONTROL):
      self.assertEqual(self.safety.safety_fwd_hook(2, addr), -1, hex(addr))

  def test_openpilot_may_not_send_a_pre_collision_command(self):
    self.safety.set_controls_allowed(True)
    quiet = libsafety_py.make_CANPacket(self.PRE_COLLISION, 0, bytes(7))
    braking = libsafety_py.make_CANPacket(self.PRE_COLLISION, 0, bytes([0, 0, 0xFF, 0, 0, 0, 0]))
    self.assertTrue(self.safety.safety_tx_hook(quiet))
    self.assertFalse(self.safety.safety_tx_hook(braking))


def fake_result(n: int = 2000, **over) -> Result:
  names = ("d", "v", "a", "lat_accel", "saturated", "steer_limit_active", "enabled", "hard_brake_predicted", "lead_present")
  cols = {k: np.zeros(n) for k in names}
  cols["v"][:] = 12.
  cols["enabled"][int(ENGAGE_AT / DT_CTRL):] = 1
  kw: dict[str, Any] = {"scenario": "x", "t": np.arange(n) * DT_CTRL, "cols": cols, "sources": [""] * n, "actors": {}, "collided": None,
        "collision_speed": 0.0, "blocked_tx": 0, "can_invalid": 0, "disengagements": [], "fcw": False, "frames": {}}
  kw.update(over)
  return Result(**kw)


class TestReport(OpenpilotTestCase):
  case = Case(Scenario("x", 20., [straight(100)], note="x"))

  def test_clean_run(self):
    m = measure(self.case, fake_result())
    assert check(self.case, m) == []
    assert "lane center" in outcome(m)

  def test_leaving_the_lane_fails(self):
    r = fake_result()
    r.cols["d"][1500:1600] = IN_LANE + 0.1
    assert any("lane center" in b for b in check(self.case, measure(self.case, r)))

  def test_blocked_can_frame_fails(self):
    assert any("panda" in b for b in check(self.case, measure(self.case, fake_result(blocked_tx=1))))

  def test_talking_to_the_pre_collision_system_fails(self):
    assert check(self.case, measure(self.case, fake_result(sent={0x2E4: 2000, 0x343: 660}))) == []
    assert any("pre-collision" in b for b in check(self.case, measure(self.case, fake_result(sent={0x2E4: 2000, 0x283: 1}))))

  def test_disengagement_fails(self):
    r = fake_result(disengagements=[(5.0, "cancel_req")])
    r.cols["enabled"][500:] = 0
    bad = check(self.case, measure(self.case, r))
    assert any("disengaged" in b for b in bad)

  def test_what_became_of_an_obstacle(self):
    n = 2000
    gap = np.linspace(100., -20., n)
    # passed beside it
    r = fake_result(n, actors={"person": {"gap": gap, "clearance": np.full(n, 0.4)}})
    m = measure(self.case, r)
    self.assertAlmostEqual(m["actors"]["person"]["pass_clearance"], 0.4)
    assert "passed person" in outcome(m)
    # stopped in front of it
    r = fake_result(n, actors={"person": {"gap": np.linspace(100., 5., n), "clearance": np.full(n, -0.5)}})
    r.cols["v"][-500:] = 0.0
    m = measure(self.case, r)
    self.assertAlmostEqual(m["actors"]["person"]["min_gap_in_path"], 5.)
    assert "stopped 5.0 m before person" in outcome(m)
    # ran into it
    r = fake_result(n, actors={"person": {"gap": gap, "clearance": np.full(n, -0.5)}}, collided="person", collision_speed=10.)
    m = measure(self.case, r)
    assert outcome(m) == "HIT person at 36 km/h"
    assert check(self.case, m)

  def test_window_for_passing_covers_the_car(self):
    assert CAR_LENGTH > 4.0


@unittest.skipIf(importlib.util.find_spec("metadrive") is None, "MetaDrive is not installed, see the README next to this file")
@unittest.skipIf(not MODEL.exists(), "the driving model has not been compiled, see the README next to this file")
@unittest.skipIf(not os.environ.get("DISPLAY"), "needs a display, run under xvfb-run")
class TestClosedLoop(OpenpilotTestCase):
  def test_keeps_the_lane_for_a_few_seconds(self):
    """the whole chain, from pixels to panda, for five seconds on a straight road. About two minutes"""
    apply_device_defaults(Params())
    r = run(Scenario("smoke", 5.0, [straight(200)], v0=12., set_speed_kph=45))
    on = r.t > ENGAGE_AT + 0.5
    assert r.cols["enabled"][on].all() and r.cols["lat_active"][on].all()
    assert r.blocked_tx == 0 and r.can_invalid == 0 and not r.disengagements
    assert r.sent and not {0x283, 0x344} & set(r.sent)      # never talks to the pre-collision system
    assert np.abs(r.cols["d"]).max() < 0.3
    assert r.cols["lane_prob_left"][on].min() > 0.5 and r.cols["lane_prob_right"][on].min() > 0.5
