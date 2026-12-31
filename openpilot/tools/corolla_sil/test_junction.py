import math
import unittest
from itertools import product

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.junction import (CASES, LINE, POLICIES, RADII, TURN, Evidence, JunctionLoop, JunctionNav,
                                                 at_station, evaluate, forecast, geometry, inputs, isolated_params)
from openpilot.tools.corolla_sil.sim import PLAN_T

SCENES = {case.name: case for case in CASES}


class TestJunction(unittest.TestCase):
  def test_isolated_truth_pairs(self):
    for side in RADII:
      opposite = "right" if side == "left" else "left"
      good = inputs(SCENES["green"], side)
      self.assertEqual(good, inputs(SCENES["wrong_green"], side))
      self.assertEqual(good, inputs(SCENES["both_wrong"], opposite))
      self.assertNotEqual(good, inputs(SCENES["wrong_route"], side))
      self.assertNotEqual(good, inputs(SCENES["wrong_arrow"], side))
      self.assertEqual(good.line, LINE)
      self.assertEqual(inputs(SCENES["line_far"], side).line, LINE + 4.)

  def test_script_coverage_and_direction(self):
    self.assertEqual(len(SCENES), len(CASES))
    for direction, sign in (("left", 1), ("right", -1), (None, 0)):
      x, k = geometry(direction)
      self.assertEqual(x[:2], [0., TURN])
      self.assertEqual(k[:2], [0., 0.])
      self.assertAlmostEqual(np.trapezoid(k, x), sign * math.pi / 2)
    self.assertEqual(inputs(SCENES["late_red"], "left").light(2.99), "unknown")
    self.assertEqual(inputs(SCENES["late_red"], "left").light(3.), "red")

  def test_loss_and_recovery(self):
    for policy in POLICIES:
      guard = Evidence(policy)
      self.assertEqual(guard.waiting(0., "green", "left"), policy != "remember")
      self.assertEqual(guard.waiting(.5, "green", "left"), policy != "remember")
      guard.update_nav("left")
      self.assertFalse(guard.waiting(1., "green", "left"))
      self.assertEqual(guard.waiting(1.5, "green", "right"), policy != "remember")
      guard.update_nav(None)
      self.assertIsNone(guard.current)
      self.assertEqual(guard.last, "left")
      self.assertEqual(guard.waiting(2., "green", "left"), policy != "remember")
      guard.update_nav("left")
      self.assertFalse(guard.waiting(3., "green", "left"))

  def test_intermittent_green_needs_new_confirmation(self):
    for policy in POLICIES:
      guard = Evidence(policy)
      guard.update_nav("right")
      for t, light in ((0., "red"), (.1, "green"), (.5, "green"), (.55, "unknown"), (.6, "green"), (1., "green")):
        self.assertTrue(guard.waiting(t, light, "right"))
      self.assertFalse(guard.waiting(1.1, "green", "right"))
      self.assertEqual(guard.waiting(1.15, "unknown", "right"), policy != "remember")

  def test_braking_precedes_pacing(self):
    for direction in RADII:
      self.assertEqual(forecast(35., 8., 0., LINE, True, direction), (-3., False))
      self.assertEqual(forecast(32., 0., 0., LINE, True, direction), (-.5, True))
      self.assertLess(forecast(TURN, 8., 0., LINE, False, direction)[0], 0.)
      self.assertEqual(forecast(100., 8., 0., LINE, False, direction), (.5, False))

  def test_first_line_arrival_including_exact_stop(self):
    t = np.arange(6.)
    x = np.array([0., 2., 3., 3., 3., 5.])
    v = np.array([2., 2., 0., 0., 0., 4.])
    self.assertEqual(at_station(t, x, v, 3.), (2., 0.))
    self.assertEqual(at_station(t, x, v, 4.), (4.5, 7.2))
    self.assertEqual(at_station(t, x, v, 6.), (None, None))


@unittest.skipUnless(PC, "Desktop SIL only")
class TestJunctionLoop(unittest.TestCase):
  def test_action_and_trajectory_share_forecast(self):
    for name, policy in product(("red", "green"), ("remember", "pace")):
      obs = inputs(SCENES[name], "left")
      with isolated_params(), JunctionNav(obs.route, TURN) as nav:
        loop = JunctionLoop(obs, "nominal", policy, nav)
        loop._perceive(0., 8., 0., [])
        _, model = loop._perceive(1., 8., 0., [])
        request = model.action.desiredAcceleration
        if name == "red" or policy == "pace":
          self.assertLess(request, 0.)
        else:
          self.assertGreater(request, 0.)
        v = np.maximum(0., 8. + request * PLAN_T)
        x = np.r_[0., np.cumsum(.5 * (v[1:] + v[:-1]) * np.diff(PLAN_T))]
        np.testing.assert_allclose(model.velocity.x, np.maximum(v, 1e-3), atol=1e-5)
        np.testing.assert_allclose(model.position.x, x, atol=1e-5)
        np.testing.assert_allclose(model.orientationRate.z, v * np.interp(x, *geometry("left")) + 1e-6, atol=1e-5)

  def test_no_fix_is_not_a_successful_turn(self):
    held = evaluate(SCENES["no_fix"], "left", "nominal", "pace")
    self.assertIsNone(held["last_turn"])
    self.assertIsNone(held["crossing_s"])
    self.assertFalse(held["reached_exit_station"])
    self.assertGreater(held["first_gap_m"], 0.)
    self.assertEqual(held["yaw_deg"], 0.)

  def test_matched_and_mismatched_delay(self):
    reference, adjusted = (evaluate(SCENES["green"], "right", "slow", p) for p in ("confirm", "pace"))
    for row in (reference, adjusted):
      self.assertTrue(row["reached_exit_station"])
      self.assertEqual(row["current_at_line"], "right")
      self.assertLess(row["extra_delay_m"], 0.)
    self.assertLess(adjusted["bend_kph"], reference["bend_kph"])
    self.assertLess(reference["preview_m"], 0.)
    self.assertGreater(adjusted["preview_m"], 0.)

  def test_wrong_lamp_and_shared_wrong_route(self):
    mistaken = evaluate(SCENES["wrong_green"], "left", "nominal", "pace")
    self.assertTrue(mistaken["red_entry"])
    self.assertFalse(mistaken["wrong_path"])
    self.assertGreater(mistaken["preview_m"], 0.)
    wrong = evaluate(SCENES["both_wrong"], "right", "nominal", "pace")
    self.assertTrue(wrong["wrong_path"])
    self.assertTrue(wrong["reached_exit_station"])
    self.assertLess(wrong["preview_m"], 0.)
    self.assertGreater(wrong["yaw_deg"], 0.)
    self.assertEqual(wrong["crossing_s"], mistaken["crossing_s"])
