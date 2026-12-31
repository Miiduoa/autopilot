"""Single-scooter observation, footprint and paired score boundaries."""
import unittest
from dataclasses import replace

import numpy as np

from openpilot.common.hardware import PC
from openpilot.tools.corolla_sil.scooter import CENTER, SPEEDS, check_bounds, evaluate, scenes
from openpilot.tools.corolla_sil.yield_trials import first_contact


class TestScooter(unittest.TestCase):
  def test_same_approach_and_ground_truth(self):
    cases = scenes()
    self.assertEqual(len(cases), 12)
    self.assertEqual(len({s.approach for s in cases}), 1)
    for kph in SPEEDS:
      group = [s for s in cases if s.truth and np.isclose(s.truth.actor.speed * 3.6, kph)]
      self.assertEqual({s.name for s in group}, {"open", "van", "hidden_3500", "hidden_5000"})
      self.assertEqual(len({s.truth for s in group}), 1)
      for scene in group:
        self.assertEqual(scene.truth, scene.camera.source)
        self.assertEqual(scene.camera.delay_ms, 150)

  def test_geometry_and_preview_guard(self):
    for scene in scenes():
      motion = scene.truth
      assert motion is not None
      actor = motion.actor
      check_bounds(actor)
      np.testing.assert_allclose(actor.bounds, [37.125, 42.505])
      self.assertAlmostEqual(motion.y(CENTER - actor.half_time), -1.9)
      self.assertAlmostEqual(motion.y(CENTER + actor.half_time), 1.9)
      with self.assertRaises(ValueError):
        check_bounds(replace(actor, station=38.))

  def test_blackout_ends_at_capture_not_delivery(self):
    for scene in scenes():
      if scene.name.startswith("hidden_"):
        end = scene.camera.blackout[1]
        self.assertIsNone(scene.camera.sample(end - 50, 18.))
        obs = scene.camera.sample(end, 18.)
        assert obs is not None
        self.assertEqual(obs.ms, end)
        self.assertAlmostEqual(obs.near, 37.125)
        self.assertAlmostEqual(obs.bound, 1.9)

  def test_opaque_van_is_not_a_blackout(self):
    cameras = {s.name: s.camera for s in scenes() if s.truth and np.isclose(s.truth.actor.speed * 3.6, 35.)}
    self.assertIsNotNone(cameras["van"].sample(0, 0.))
    self.assertIsNotNone(cameras["open"].sample(5550, 20.))
    self.assertIsNone(cameras["van"].sample(5550, 20.))
    self.assertIsNotNone(cameras["van"].sample(5750, 20.))
    # At 50 km/h the scooter starts outside the field of view even without a van.
    fast = next(s for s in scenes() if s.name == "open" and s.truth and np.isclose(s.truth.actor.speed * 3.6, 50.))
    self.assertIsNone(fast.camera.sample(0, 0.))

  def test_swept_rectangle_front_side_and_rear_corner(self):
    # Coarse ego samples require interpolating both ends of the overlap.
    t = np.arange(20.)
    for scene in scenes():
      if scene.name != "open":
        continue
      motion = scene.truth
      assert motion is not None
      low, high = motion.actor.bounds
      enters = CENTER - motion.actor.half_time
      self.assertEqual(first_contact(t, t * low / CENTER, motion)[1], "front")
      self.assertEqual(first_contact(t, t * (low + high) / (2 * enters), motion), (enters, "side"))
      self.assertEqual(first_contact(t, t * high / enters, motion)[1], "corner")
      self.assertEqual(first_contact(t, t * high / (enters - .001), motion), (None, None))


@unittest.skipUnless(PC, "Desktop simulation only")
class TestScooterReplay(unittest.TestCase):
  def test_delayed_prediction_and_separate_truth_scoring(self):
    scene = scenes()[0]
    ignored, predicted = evaluate(scene, "nominal")
    self.assertEqual((ignored["method"], predicted["method"]), ("ignored", "predict"))
    self.assertIsNone(ignored["delivery_s"])
    self.assertAlmostEqual(predicted["delivery_s"] - predicted["capture_s"], .15)
    self.assertLessEqual(predicted["delivery_s"], predicted["changed_s"])
    self.assertLessEqual(predicted["changed_s"], predicted["command_s"])
    self.assertLess(predicted["command_s"], predicted["decel_s"])
    self.assertIsNone(predicted["contact_s"])
    self.assertTrue(predicted["cleared_zone"])
    self.assertGreater(predicted["separation_s"], 0.)
