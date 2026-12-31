"""Test consistency of successive image rays in the current depth plane."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import factor_plane as plane
from openpilot.tools.corolla_sil.test_moving_projection import series, trajectory

CAMERA = np.column_stack([np.eye(3), np.zeros(3)])


class TestPlane(unittest.TestCase):
  def test_moving_camera_with_offset_and_rotation(self):
    # Every ray passes through a point with the same world Z despite
    # changing depth estimates and a moving, rotating optical center.
    pose = trajectory(6, dx=.12, dz=.65)
    center = np.array([.2, -.03, .02])
    p2 = np.column_stack([np.eye(3), -center])
    observations = []
    for i, transform in enumerate(pose.integrated):
      angle = .02*i
      a, b = np.sin(angle), np.cos(angle)
      transform[:3, :3] = [[b, 0., a], [0., 1., 0.], [-a, 0., b]]
      world = np.array([4.5 - i*.1, 1.5, 30.])
      point = transform[:3, :3].T @ (world-transform[:3, 3])
      scale = 1. + .01*(5-i)
      observations.append([i, 3, *(center + (point-center)*scale)])
    data = plane.predict(np.array(observations), pose, p2, 0)
    self.assertFalse(data.reference.original[-1])
    self.assertTrue(data.reference.proposed[-1])
    self.assertTrue(data.selected[-1])
    self.assertAlmostEqual(data.speed[-1], -1.)
    self.assertAlmostEqual(data.slope[-1], -1.)

  def test_depth_drift_at_fixed_bearing(self):
    for sign in (-1., 1.):
      rows = series(sign*np.array([4.3, 4.2, 4.1]))
      rows[:, 4] = np.abs(rows[:, 2])*5.
      support = plane.predict(rows, trajectory(3), CAMERA)
      self.assertTrue(support.reference.proposed[-1])
      self.assertTrue(support.valid[-1])
      self.assertAlmostEqual(support.speed[-1], 0.)
      self.assertAlmostEqual(support.slope[-1], 0.)
      self.assertFalse(support.selected.any())

  def test_real_forward_motion_can_also_create_constant_bearing(self):
    # True x(t)=4.2-t and z(t)=21-5t are indistinguishable from scale drift here.
    rows = series([4.2, 4.1, 4.])
    rows[:, 4] = [21., 20.5, 20.]
    hit = plane.predict(rows, trajectory(3), CAMERA)
    self.assertTrue(hit.reference.proposed[-1])
    self.assertFalse(hit.selected[-1])
    self.assertAlmostEqual(rows[-1, 2] - 2.8, 1.2)

  def test_short_history_dropouts_and_originals(self):
    rows = series([4.3, 4.2, 4.1, 4., 3.9, 3.8, .1])[[0, 1, 2, 4, 5, 6]]
    result = plane.predict(rows, trajectory(7), CAMERA, 2)
    np.testing.assert_array_equal(result.selected, [False, False, True, False, False, True])
    self.assertTrue(result.reference.original[-1])
    self.assertFalse(result.valid[-1])
    self.assertTrue(result.valid[2])

  def test_no_future_or_gps_dependency(self):
    rows = series(np.array([4.4, 4.3, 4.2, 4.1, 4., 3.9, 3.8, 3.7]))
    changed = trajectory(8, dz=.5, gps_dx=100.)
    changed.integrated[5:, 0, 3] = 30.
    rows[5:, 2] = -40.
    for start in (None, 0, 2):
      short = plane.predict(rows[:5], trajectory(5, dz=.5), CAMERA, start)
      full = plane.predict(rows, changed, CAMERA, start)
      for key in ("speed", "slope", "valid", "selected"):
        np.testing.assert_array_equal(getattr(short, key), getattr(full, key)[:5])

  def test_invalid_and_behind_camera(self):
    p = np.ones((3, 3))
    for q in (np.zeros((2, 3)), p+np.nan, np.ones((3, 4))):
      with self.assertRaises(ValueError):
        plane.speeds(p, q)
    self.assertIsNone(plane.speeds(p, p))
    for camera in (np.zeros((3, 4)), CAMERA+np.nan, np.ones((2, 3))):
      with self.assertRaises(ValueError):
        plane.predict(series([2., 1., 0.]), trajectory(3), camera)
    empty = plane.predict(np.empty((0, 5)), trajectory(3), CAMERA)
    self.assertEqual(len(empty.selected), 0)
