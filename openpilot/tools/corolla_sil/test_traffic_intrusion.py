import unittest

import numpy as np

from openpilot.tools.corolla_sil.traffic import FT
from openpilot.tools.corolla_sil.traffic_intrusion import WIDTH, intersects, intrusion


class TestTrafficIntrusion(unittest.TestCase):
  def test_overlap_must_be_simultaneous(self):
    # Second row passes through each coordinate interval, at disjoint times.
    p = np.array([[-2., -3.], [0., -3.], [0., 1.], [0., 1.01], [3., 2.]])
    v = np.array([[1., 1.], [1., 1.], [0., 0.], [0., 0.], [-1., -1.]])
    np.testing.assert_array_equal(intersects(p, v, np.full_like(p, -1.), np.ones_like(p)), [True, False, True, False, True])

  def test_measured_side_motion_and_history(self):
    # At capture, the other center is a full lane to the right of the target.
    # Previously it was another 0.5 m farther right. Both front centers move forward at the same speed.
    data = np.zeros((14, 18))
    data[:7, 0], data[7:, 0] = 1., 2.
    data[:, 5] = np.tile(np.arange(7) * 1.5 / FT, 2)
    data[7:, 4] = (2.5 * WIDTH + np.linspace(.5, -.1, 7)) / FT
    data[7:, 8:10] = [15., 6.]
    frame = np.array([5, 12])
    self.assertTrue(intrusion(data, 5, frame, 2))
    data[[6, 13], 4:6] = 10000.  # future rows are never used
    self.assertTrue(intrusion(data, 5, frame, 2))
    data[7, 0] = 3.  # not enough observations of this ID for a speed estimate
    self.assertFalse(intrusion(data, 5, frame, 2))
    data[12, 4] = 1.5 * WIDTH / FT
    self.assertTrue(intrusion(data, 5, frame, 2))
    self.assertFalse(intrusion(data, 5, np.array([5]), 2))
