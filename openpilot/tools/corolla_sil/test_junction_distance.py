import math
import unittest

import numpy as np

from openpilot.tools.corolla_sil.junction import TURN, geometry
from openpilot.tools.corolla_sil.junction_distance import estimates, shifted
from openpilot.tools.corolla_sil.junction_nav import JunctionNav


class TestJunctionDistance(unittest.TestCase):
  def test_perpendicular_error_moves_navd_distance(self):
    with JunctionNav("left", TURN) as nav:
      nav.step(0., 0.)
      for i, north in enumerate((6., -6.), start=1):
        direction, radial, projection = estimates(nav, float(i), 32., 0., north)
        self.assertEqual(direction, "left")
        self.assertAlmostEqual(radial, TURN - math.hypot(32., north), delta=.001)
        self.assertAlmostEqual(projection, TURN - 32., delta=.001)
        self.assertLess(radial, projection - .5)

  def test_both_estimates_share_longitudinal_error(self):
    with JunctionNav("right", TURN) as nav:
      nav.step(0., 0.)
      for i, east in enumerate((-1., 0., 1.), start=1):
        direction, radial, projection = estimates(nav, float(i), 30., east, 0.)
        self.assertEqual(direction, "right")
        self.assertAlmostEqual(radial, TURN - 30. - east, delta=.001)
        self.assertAlmostEqual(radial, projection, delta=.001)

  def test_errors_can_cancel(self):
    with JunctionNav("right", TURN) as nav:
      nav.step(0., 0.)
      _, radial, projection = estimates(nav, 5., 32., -.5, 6.)
      self.assertAlmostEqual(radial, TURN - 32., delta=.1)
      self.assertAlmostEqual(projection, TURN - 32. + .5, delta=.001)

  def test_preserves_turn_direction_and_shape(self):
    for direction in ("left", "right"):
      s, k = geometry(direction)
      for offset in (-1., 0., 1.):
        station, curvature = shifted(direction, TURN + offset)
        self.assertEqual(station[0], 0.)
        np.testing.assert_allclose(np.subtract(station[1:], s[1:]), offset, atol=1e-10)
        self.assertEqual(curvature, k)
        self.assertAlmostEqual(np.trapezoid(curvature, station), np.trapezoid(k, s))
