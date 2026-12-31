"""Geometry, delayed pose history and failure cases for the desktop replay."""
import unittest

import numpy as np

from openpilot.common.hardware import PC
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import STEER_LIMIT_LAT_ACCEL
from openpilot.tools.corolla_sil.junction import geometry
from openpilot.tools.corolla_sil.junction_feedback import DELAYS, PREVIEW, replay_path
from openpilot.tools.corolla_sil.junction_path import evaluate_path

FP = "TOYOTA_COROLLA_TSS2"
RIGHT = geometry("right")


@unittest.skipUnless(PC, "Desktop simulation only")
class TestJunctionFeedback(unittest.TestCase):
  @staticmethod
  def replay(bias, speed=4., curve=RIGHT, delay=.32):
    t = np.arange(2201) * .01
    return replay_path(t, speed * t, np.full_like(t, speed), curve, FP, delay, bias)

  def test_delayed_preview_matches_existing_replay_exactly(self):
    t = np.arange(2401) * .01
    v = 4. + np.sin(t)
    x = np.r_[0., np.cumsum(.005 * (v[:-1] + v[1:]))]
    for delay in DELAYS[1:]:
      original = evaluate_path(t, x, v, RIGHT, RIGHT, FP, delay, PREVIEW)
      self.assertEqual(replay_path(t, x, v, RIGHT, FP, delay).result, original)

  def test_mirror_and_sign(self):
    left = (RIGHT[0], [-k for k in RIGHT[1]])
    a = self.replay(.4)
    b = self.replay(-.4, curve=left)
    self.assertLess(a.request[0], 0.)  # measured left of center, correct right
    np.testing.assert_allclose(a.rear, b.rear.conjugate())
    np.testing.assert_allclose(a.curvature, -b.curvature)
    self.assertAlmostEqual(a.result.margin_m, b.result.margin_m)

  def test_bias_can_reverse_the_gain(self):
    baseline = self.replay(None)
    corrected = self.replay(0.)
    biased = self.replay(-.4)
    self.assertLess(corrected.peak_error_m, baseline.peak_error_m)
    self.assertGreater(corrected.result.margin_m, 0.)
    self.assertLess(biased.result.margin_m, 0.)

  def test_excess_speed_saturates_curvature(self):
    fast = self.replay(0., speed=8.)
    limit = np.interp(8., *STEER_LIMIT_LAT_ACCEL[FP]) / 8.**2
    self.assertTrue(np.any(np.abs(fast.request) > limit))
    np.testing.assert_allclose(fast.curvature, np.clip(fast.request, -limit, limit))
    self.assertLess(fast.result.margin_m, 0.)

  def test_no_anticipation_of_changed_speed_or_travel(self):
    # Change the next sample while on the entry ramp. Even a zero-delay
    # request must not use the new value. Physical motion can then diverge.
    t = np.arange(1601) * .01
    j = 1150
    v = np.full_like(t, 4.)
    x = 4. * t
    changed_v = np.where(t > t[j], 6., v)
    changed_x = x + 2. * np.maximum(0., t - t[j])
    for delay in DELAYS:
      a = replay_path(t, x, v, RIGHT, FP, delay, .1)
      b = replay_path(t, changed_x, changed_v, RIGHT, FP, delay, .1)
      np.testing.assert_array_equal(a.request[:j+1], b.request[:j+1])
      np.testing.assert_array_equal(a.rear[:j+1], b.rear[:j+1])
      self.assertNotAlmostEqual(a.rear[-1], b.rear[-1])

  def test_stops_freeze_pose_not_request_time(self):
    with np.errstate(divide="raise", invalid="raise"):
      still = self.replay(.4, speed=0.)
    self.assertEqual(len(still.rear), 1)
    self.assertFalse(still.result.exited)
    self.assertAlmostEqual(still.result.margin_m, .85)
    t = np.arange(2201) * .01
    x = np.where(t < 11.5, 4. * t, np.maximum(46., 4. * (t - 5.)))
    v = np.where((t >= 11.5) & (t <= 16.5), 0., 4.)
    a = replay_path(t[:1151], x[:1151], v[:1151], RIGHT, FP, .32, .1)
    b = replay_path(t, x, v, RIGHT, FP, .32, .1)
    np.testing.assert_array_equal(a.rear, b.rear[:len(a.rear)])
    # Every request originating in the pause sees one fixed historical pose.
    np.testing.assert_allclose(b.request[1150:1182], b.request[1150])

  def test_invalid_delay_and_bias(self):
    with self.assertRaises(ValueError):
      self.replay(0., delay=-.1)
    with self.assertRaises(ValueError):
      self.replay(float("nan"))
