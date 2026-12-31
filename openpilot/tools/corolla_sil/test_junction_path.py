"""Kinematic junction replay with independently specified route and choice."""
import math
import unittest

import numpy as np

from openpilot.tools.corolla_sil.junction_path import BODY, _margin, evaluate_path
from openpilot.tools.corolla_sil.route_turns import APPROACH, LANE_WIDTH, RAMP, quarter_turn

CAR = "TOYOTA_COROLLA_TSS2"
START = 44.


def turn(radius=12., left=True):
  s, k = quarter_turn(radius, left)
  return [0., *(p - APPROACH + START for p in s[1:])], k


LEFT = turn()
RIGHT = turn(left=False)


def replay(speed=4., choice=LEFT, intended=LEFT, delay=0., preview=0.):
  t = np.arange(3001) * .01
  return evaluate_path(t, speed * t, np.full_like(t, speed), choice, intended, CAR, delay, preview)


class TestJunctionPath(unittest.TestCase):
  def test_full_body_on_mirrored_arcs(self):
    for radius in (12., 18.):
      for left in (True, False):
        curve = turn(radius, left)
        r = replay(choice=curve, intended=curve)
        self.assertTrue(r.exited)
        self.assertAlmostEqual(r.end_yaw_deg, 90. if left else -90., delta=.001)
        # The outer front corner traces a larger arc than either axle.
        outer = math.hypot(radius + .90, 4.63 - .95)
        self.assertAlmostEqual(r.margin_m, LANE_WIDTH / 2 - (outer - radius), delta=.001)

  def test_standstill_and_body_overhang(self):
    with np.errstate(divide="raise", invalid="raise"):
      still = replay(speed=0., delay=.2, preview=.2)
    self.assertFalse(still.exited)
    self.assertEqual(still.end_yaw_deg, 0.)
    self.assertAlmostEqual(still.margin_m, .85)
    # The nose reaches the intended bend before the rear axle starts to turn.
    t = np.arange(1101) * .01
    approach = evaluate_path(t, 4. * t, np.full_like(t, 4.), LEFT, LEFT, CAR, 0., 0.)
    self.assertFalse(approach.exited)
    self.assertEqual(approach.end_yaw_deg, 0.)
    self.assertLess(approach.margin_m, still.margin_m)
    self.assertGreater(approach.margin_m, 0.)

  def test_long_pause_consumes_time_but_no_distance(self):
    t = np.arange(3001) * .01
    # Hold at station 46, partway up the first curvature ramp.
    x = np.where(t < 11.5, 4. * t, np.maximum(46., 4. * (t - 5.)))
    v = np.where((t >= 11.5) & (t <= 16.5), 0., 4.)

    def until(n):
      return evaluate_path(t[:n], x[:n], v[:n], LEFT, LEFT, CAR, .2, 0.)

    self.assertEqual(until(1151), until(1651))
    # For the first 0.8 m after restarting the delayed station is constant
    # instead of trailing by 0.8 m. The extra curvature integral is triangular.
    extra = (.2 * 4.) ** 2 / (2 * RAMP * 12.)
    self.assertAlmostEqual(until(len(t)).end_yaw_deg, 90. + math.degrees(extra), places=6)

  def test_wrong_direction_scored_against_intended_route(self):
    wrong = replay(choice=RIGHT)
    self.assertTrue(wrong.exited)  # station threshold only
    self.assertAlmostEqual(wrong.end_yaw_deg, -90.)
    self.assertLess(wrong.margin_m, -10.)
    self.assertAlmostEqual(wrong.margin_m, replay(intended=RIGHT).margin_m)

  def test_delay_preview_and_acceleration_limit(self):
    ideal = replay()
    lag = replay(delay=.2)
    matched = replay(delay=.2, preview=.2)
    self.assertLess(lag.margin_m, 0.)
    self.assertAlmostEqual(matched.margin_m, ideal.margin_m)
    fast = replay(speed=8., delay=.2, preview=.2)
    self.assertLess(fast.end_yaw_deg, 45.)
    self.assertLess(fast.margin_m, 0.)

  def test_exit_clips_last_step_on_reference_not_chosen_curve(self):
    # The chosen route is still in its constant-radius arc when the
    # intended route's exit falls between two control ticks.
    r = replay(choice=turn(25.))
    end = LEFT[0][-1] + 10.
    self.assertTrue(r.exited)
    self.assertAlmostEqual(r.end_yaw_deg, math.degrees((end - START - RAMP / 2) / 25.))
    t = np.arange(math.floor(end / .04) + 1) * .01
    self.assertFalse(evaluate_path(t, 4. * t, np.full_like(t, 4.), LEFT, LEFT, CAR, 0., 0.).exited)

  def test_projection_bounds_match_exhaustive_perimeter_distances(self):
    # Include endpoints and interior projections on nonuniform segments.
    ref = np.array([-5., 0., 3., 5.+2j, 6.+5j, 6.+24j])
    rear = np.linspace(0., 10., 80) + 1j * np.linspace(0., 7., 80) ** 2 / 4.
    heading = np.exp(1j * np.linspace(0., math.pi / 2, len(rear)))
    self.assertIn((4.63 / 2 - .95) + .9j, BODY)
    points = (rear[:, None] + heading[:, None] * BODY).ravel()
    relative = points[:, None] - ref[:-1]
    segment = np.diff(ref)
    fraction = np.clip((relative / segment).real, 0., 1.)
    worst = np.abs(relative - fraction * segment).min(axis=1).max()
    self.assertAlmostEqual(_margin(ref, rear, heading), LANE_WIDTH / 2 - worst)

  def test_reject_invalid_samples(self):
    for t, x, v in (([0., 1.], [0., -1.], [1., 1.]), ([0., 0.], [0., 0.], [0., 0.]), ([0., 1.], [0., 1.], [0., math.nan])):
      with self.assertRaises(ValueError):
        evaluate_path(np.array(t), np.array(x), np.array(v), LEFT, LEFT, CAR, 0., 0.)
