"""Causal crossing forecasts on synthetic tracks and moving cameras."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.crossing_forecast import EXTENDED, HORIZON, crosses, forecast
from openpilot.tools.corolla_sil.moving_gate import swept_observations
from openpilot.tools.corolla_sil.test_moving_projection import series, trajectory


class TestCrossingForecast(unittest.TestCase):
  def test_horizons_clip_and_both_directions(self):
    self.assertEqual((HORIZON, EXTENDED), (1.7, 3.2))
    for sign in (-1., 1.):
      for distance, old, new in ((5.449, True, True), (5.451, False, True), (9.199, False, True), (9.201, False, False)):
        rows = series(sign * (distance + np.array([2., 1., 0.])))
        f = forecast(rows, trajectory(3))
        self.assertEqual((f.vx[-1], f.slope[-1]), (-sign * 2.5, -sign * 2.5))
        self.assertEqual((f.original[-1], f.proposed[-1]), (old, new))
      # Include the starting boundary even when moving away, and a sweep through the entire band.
      x = sign * np.array([1.2, 1.201, 1.5])
      v = sign * np.array([1., 1., -2.])
      np.testing.assert_array_equal(crosses(x, v, HORIZON), [True, False, True])

  def test_inclusive_endpoint_rounding_in_the_longer_prediction(self):
    for sign in (-1., 1.):
      edge = sign * np.array([4.6, 4.5, 4.4])
      f = forecast(series(edge), trajectory(3))
      self.assertFalse(f.original[-1])
      self.assertTrue(f.proposed[-1])
      self.assertFalse(forecast(series(edge + sign*1e-7), trajectory(3)).proposed[-1])

  def test_extension_requires_both_slopes_but_never_removes_an_original(self):
    # Five identical samples make the median pairwise slope zero despite the first outlier.
    for xs, least_squares, median, old, new in (([4.7, 4., 4., 4., 4., 4.], -1., 0., False, False),
                                               ([3.1, 4.4, 4.3, 4.2, 4.1, 4.], 1., -1., False, False),
                                               ([5.4, 4., 4., 4., 4., 4.], -2., 0., True, True),
                                               ([4.5, 4.4, 4.3, 4.2, 4.1, 4.], -1., -1., False, True)):
      with self.subTest(xs=xs):
        f = forecast(series(xs), trajectory(6))
        self.assertAlmostEqual(f.vx[-1], least_squares)
        self.assertAlmostEqual(f.slope[-1], median)
        self.assertEqual((f.original[-1], f.proposed[-1]), (old, new))

  def test_warm_history_but_only_current_captures_eligible(self):
    motion = trajectory(8)
    rows = series([.1, 4.5, 4.4, 4.3, 4.2, 4.1, 4., 3.9])
    warm = forecast(rows, motion, 6)
    cold = forecast(rows[6:], motion, 6)
    np.testing.assert_array_equal(warm.count, [1, 2, 3, 4, 5, 6, 6, 6])
    self.assertFalse(warm.original.any())
    np.testing.assert_array_equal(warm.proposed, np.arange(8) >= 6)
    np.testing.assert_allclose(warm.vx[6:], -1.)
    np.testing.assert_allclose(warm.slope[6:], -1.)
    self.assertFalse(cold.proposed.any())
    np.testing.assert_array_equal(cold.vx, 0.)
    np.testing.assert_array_equal(cold.slope, 0.)
    self.assertTrue(forecast(rows, motion).original[0])

  def test_gaps_and_tracks_reset_independently(self):
    a = series([4.5, 4.4, 4.3, 4.2, 4.1, 4., 3.9])
    b = a.copy()
    b[:, 1], b[:, 2] = 2, -a[:, 2]
    rows = np.stack([a, b], axis=1).reshape(-1, 5)
    rows = rows[~((rows[:, 0] == 3) & (rows[:, 1] == 1))]
    f = forecast(rows, trajectory(7))
    one = rows[:, 1] == 1
    np.testing.assert_array_equal(f.count[one], [1, 2, 3, 1, 2, 3])
    np.testing.assert_array_equal(f.count[~one], [1, 2, 3, 4, 5, 6, 6])
    for estimate in (f.vx, f.slope):
      np.testing.assert_allclose(estimate[one], [0., 0., -1., 0., 0., -1.])
      np.testing.assert_allclose(estimate[~one], [0., 0., 1., 1., 1., 1., 1.])
    np.testing.assert_array_equal(f.proposed[one], [False, False, True, False, False, True])

  def test_rotating_camera_projects_absolute_motion_on_requested_axis(self):
    motion = trajectory(9, gps_dx=50., dx=.3, dz=.6)
    for i, pose in enumerate(motion.integrated):
      a = .05 * i
      pose[:3, :3] = [[np.cos(a), 0., np.sin(a)], [0., 1., 0.], [-np.sin(a), 0., np.cos(a)]]
    for velocity in (np.zeros(3), np.array([1.2, .1, -.7])):
      world = np.array([4., 1., 22.]) + .1 * np.arange(9)[:, None] * velocity
      rows = np.array([[i, 1, *(p[:3, :3].T @ (world[i] - p[:3, 3]))] for i, p in enumerate(motion.integrated)])
      for start in (None, 3):
        f = forecast(rows, motion, start)
        axes = motion.integrated if start is None else np.repeat(motion.integrated[3:4], 9, axis=0)
        local = np.array([p[:3, :3].T @ (point - p[:3, 3]) for point, p in zip(world, axes, strict=True)])
        np.testing.assert_allclose(f.x, local[:, 0])
        np.testing.assert_allclose(f.z, local[:, 2])
        expected = axes[2:, :3, 0] @ velocity
        for estimate in (f.vx, f.slope):
          np.testing.assert_allclose(estimate[2:], expected, atol=1e-12)

  def test_future_captures_poses_and_gps_do_not_change_prefix(self):
    rows = series(4.5 - .1 * np.arange(10))
    pose = trajectory(10, gps_dx=8., dz=.6)
    pose.integrated[6:, 0, 3] = 50.
    rows[6:, 2] = -20.
    for start in (None, 2):
      prefix = forecast(rows[:6], trajectory(6, dz=.6), start)
      full = forecast(rows, pose, start)
      for name in ("x", "z", "count", "vx", "slope", "original", "proposed"):
        np.testing.assert_allclose(getattr(prefix, name), getattr(full, name)[:6], atol=1e-12)

  def test_original_matches_delivered_sweeps_before_depth_filter(self):
    motion = trajectory(19, dx=.05, dz=.4)
    rows = series(3.5 - .2 * np.arange(19))[[0, 1, 2, 3, 4, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18]]
    rows[:, 4] = 50.
    for start, end in ((0, 18), (4, 16), (12, 18)):
      f = forecast(rows, motion, start)
      times, indices, depths = swept_observations(rows, motion, start, end)
      selected = np.flatnonzero(f.original & (rows[:, 0] + 2 <= end))
      self.assertTrue(len(selected))
      np.testing.assert_array_equal(indices, selected)
      np.testing.assert_array_equal(times, rows[selected, 0] + 2 - start)
      np.testing.assert_allclose(depths, f.z[selected])
      self.assertTrue((depths > 35.).all())
      self.assertTrue(f.proposed[f.original].all())

  def test_empty_and_invalid_inputs(self):
    motion = trajectory(3)
    rows = series([1., 2., 3.])
    for start in (None, 0):
      f = forecast(np.empty((0, 5)), motion, start)
      self.assertEqual((f.original.size, f.proposed.size, f.count.size), (0, 0, 0))
    for start in (-1, 3, True):
      with self.assertRaises(ValueError):
        forecast(rows, motion, start)
    for bad in (rows[:, :4], rows[::-1], rows[[0, 1, 1]], rows[0]):
      with self.assertRaises(ValueError):
        forecast(bad, motion)
    for col, value in ((0, 3.), (0, .5), (1, 0.), (1, 1.5), (2, np.nan), (3, np.inf), (4, 0.)):
      bad = rows.copy()
      bad[1, col] = value
      with self.assertRaises(ValueError):
        forecast(bad, motion)
