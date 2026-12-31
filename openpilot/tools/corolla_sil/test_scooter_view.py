"""Independent center-ray geometry checks for the 50 km/h sweep."""
import math
import unittest
from dataclasses import replace
from itertools import product

from openpilot.tools.corolla_sil.scooter import scenes
from openpilot.tools.corolla_sil.scooter_view import DELAYS_MS, FOV, trials
from openpilot.tools.corolla_sil.yielding import FRAME, CrossingGate


class TestScooterView(unittest.TestCase):
  def test_full_matrix_and_unchanged_baseline(self):
    baseline = {s.name: s for s in scenes() if s.truth and s.truth.actor.speed == 50. / 3.6}
    expected = set(product(("open", "hidden_3500"), ("nominal", "slow"), FOV, DELAYS_MS))
    runs = trials()
    self.assertEqual(len(runs), 24)
    self.assertEqual({(s.name, plant, s.camera.fov_deg, s.camera.delay_ms) for s, plant in runs}, expected)
    for scene, _ in runs:
      restored = replace(scene, camera=replace(scene.camera, fov_deg=120., delay_ms=150))
      self.assertEqual(restored, baseline[scene.name])

  def test_initial_ray_threshold(self):
    camera = next(s.camera for s, _ in trials() if s.name == "open")
    # The camera is 1.5 m behind the bumper. The synthetic target is a
    # center point, not the leading edge of a 2 m long scooter.
    lateral = 5.75 * 50. / 3.6
    required = 2. * math.degrees(math.atan2(lateral, 37.5 + 1.5))
    self.assertTrue(120. < required < 130.)
    self.assertIsNone(replace(camera, fov_deg=required - 1e-6).sample(0, 0.))
    self.assertIsNotNone(replace(camera, fov_deg=required + 1e-6).sample(0, 0.))

  def test_first_visible_frame_at_different_approach_speeds(self):
    # Independently calculate the unsigned full angle on each capture tick.
    # These are fixed-speed geometry probes, not longitudinal SIL results.
    for scene, plant in trials():
      if plant != "nominal":
        continue
      for speed in (0., 6.5, 8.2):
        expected = observed = None
        for ms in range(0, 5751, FRAME):
          t = ms / 1000.
          x = speed * t
          bearing = math.degrees(math.atan2((5.75 - t) * 50. / 3.6, 39. - x))
          masked = scene.name == "hidden_3500" and ms < 3500
          if expected is None and not masked and 2 * bearing <= scene.camera.fov_deg:
            expected = ms
          obs = scene.camera.sample(ms, x)
          if observed is None and obs is not None:
            observed = obs.ms
        with self.subTest(scene=scene.name, fov=scene.camera.fov_deg, delay=scene.camera.delay_ms, speed=speed):
          self.assertEqual(observed, expected)

  def test_blackout_release_still_requires_visibility(self):
    for scene, _ in trials():
      if scene.name != "hidden_3500":
        continue
      self.assertIsNone(scene.camera.sample(3450, 0.))
      # At release the center is still 31.25 m right of lane center.
      last_x = 39. - 31.25 / math.tan(math.radians(scene.camera.fov_deg / 2))
      self.assertIsNotNone(scene.camera.sample(3500, last_x - .001))
      self.assertIsNone(scene.camera.sample(3500, last_x + .001))

  def test_an_initial_sighting_can_end_before_prediction_window(self):
    # At fixed 30 km/h both center rays are initially visible. Only the
    # wider one remains visible when the 4 s prediction window reaches entry.
    for angle in (130, 150):
      camera = next(s.camera for s, _ in trials() if s.name == "open" and s.camera.fov_deg == angle)
      self.assertIsNotNone(camera.sample(0, 0.))
      gate = CrossingGate("predict")
      speed = 30. / 3.6
      first_flag = None
      for ms in range(0, 2000, FRAME):
        x = speed * ms / 1000.
        if gate.update(camera.sample(ms, x), x, speed) is not None:
          first_flag = ms
          break
      self.assertEqual(first_flag, 1650 if angle == 150 else None)
