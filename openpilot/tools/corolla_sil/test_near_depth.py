"""Recorded depth can differ from the longitudinal coordinate relative to the window start."""
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import near_depth as nd
from openpilot.tools.corolla_sil.test_factor_plane import CAMERA
from openpilot.tools.corolla_sil.test_moving_projection import series, trajectory


def support():
  a = np.array([True, False, False, False, False, False])
  ref = nd.factor_plane.cf.Forecast(np.ones(6), np.ones(6), np.zeros(6), np.zeros(6), np.ones(6, int), a,
                                   np.array([True, True, True, True, True, False]))
  return nd.factor_plane.Support(ref, np.zeros(6), np.zeros(6), np.ones(6, bool),
                                 np.array([True, True, False, False, False, False]))


class TestNear(unittest.TestCase):
  def test_inclusive_limit_and_retention(self):
    base = support()
    distances = np.array([40., 30., 20., np.nextafter(20., np.inf), 15., 2.])
    masks = [nd.restore(base, distances, limit).selected for limit in nd.LIMITS]
    np.testing.assert_array_equal(masks, [[1, 1, 0, 0, 1, 0], [1, 1, 1, 0, 1, 0], [1, 1, 1, 1, 1, 0]])
    np.testing.assert_array_equal(base.selected, [1, 1, 0, 0, 0, 0])

  def test_no_use_of_window_origin_as_current_range(self):
    # Apparent depth shrinks as the camera advances. A fixed bearing produces
    # a disputed extension, with current depth 20 and window-relative Z 20.2.
    rows = series([4.2, 4.1, 4.])
    rows[:, 4] = [21., 20.5, 20.]
    poses = trajectory(3, dz=.1)
    low, middle = (nd.predict(rows, poses, CAMERA, 0, limit=n) for n in (15, 20))
    self.assertEqual(middle.reference.z[-1], 20.2)
    self.assertTrue(middle.reference.proposed[-1])
    self.assertFalse(low.selected[-1])
    self.assertTrue(middle.selected[-1])

  def test_no_future_influence_or_fabricated_points(self):
    rows = series([4.2, 4.1, 4., 3.9, 3.8])
    rows[:, 4] = np.abs(rows[:, 2])*5.
    prefix = nd.predict(rows[:3], trajectory(3), CAMERA, 0, limit=20)
    rows[3:, 2] += 12.
    later = nd.predict(rows, trajectory(5, gps_dx=-100.), CAMERA, 0, limit=20)
    np.testing.assert_array_equal(later.selected[:3], prefix.selected)
    self.assertEqual(len(nd.predict(rows[:0], trajectory(5), CAMERA, limit=20).selected), 0)
    without = nd.predict(rows[[0, 2]], trajectory(3), CAMERA, limit=20)
    self.assertFalse(without.selected.any())

  def test_reject_invalid_distances_and_unpaired_masks(self):
    base = support()
    for z in (np.full(6, -1.), np.ones(5), np.full(6, np.inf), np.ones((6, 1)), np.full(6, np.nan)):
      with self.assertRaises(ValueError):
        nd.restore(base, z, 15)
    for bad in (True, -1, 0, 35):
      with self.assertRaises(ValueError):
        nd.restore(base, np.ones(6), bad)
    for mask in (np.zeros(6, bool), np.ones(6, bool), np.ones(5, bool), np.ones(6)):
      with self.assertRaises(ValueError):
        nd.restore(replace(base, selected=mask), np.ones(6), 20)
