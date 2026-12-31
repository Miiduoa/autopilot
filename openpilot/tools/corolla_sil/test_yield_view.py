import unittest

import numpy as np

from openpilot.tools.corolla_sil.yield_view import screen
from openpilot.tools.corolla_sil.yielding import CAR, PERSON, Camera, Motion


class TestOpportunity(unittest.TestCase):
  def test_fov_is_symmetric_and_full_width(self):
    for sign in (-1, 1):
      motion = Motion(CAR, 5.75, sign)
      self.assertIsNone(Camera(motion, fov_deg=90.).sample(0, 0.))
      self.assertIsNotNone(Camera(motion, fov_deg=120.).sample(0, 0.))
      self.assertIsNone(Camera(motion, fov_deg=120.).sample(5000, 36.))
    for invalid in (0., 180., float("inf"), float("nan")):
      with self.assertRaises(ValueError):
        Camera(None, fov_deg=invalid)

  def test_excludes_frame_arriving_at_contact(self):
    cam = Camera(Motion(PERSON, 0.), delay_ms=150)
    x = np.zeros(10)
    self.assertFalse(screen(cam, "inside", x, x, .15).seen)
    later = screen(cam, "inside", x, x, .15001)
    self.assertTrue(later.seen)
    self.assertEqual(later.yield_s, .15)

  def test_checks_current_position_at_delivery(self):
    cam = Camera(Motion(PERSON, 0.), delay_ms=150)
    x = np.arange(36., 40., .5)
    result = screen(cam, "inside", x, np.full_like(x, 10.), .2)
    self.assertTrue(result.seen and result.flag)
    self.assertIsNone(result.yield_s)

  def test_camera_age_shifts_detection(self):
    cam = Motion(PERSON, 5.75)
    x = np.arange(101) * .3
    for delay in (.0, .15, .35):
      result = screen(Camera(cam, round(1000 * delay)), "predict", x, np.full_like(x, 6.), 3.)
      assert result.yield_s is not None
      self.assertAlmostEqual(result.yield_s, .8 + delay)
