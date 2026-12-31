"""Causal moving-camera inputs, no images or controls needed."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.kitti_motion import Motion
from openpilot.tools.corolla_sil.moving_projection import points, predictions


def trajectory(n, gps_dx=0., dx=0., dz=0.):
  integrated = np.repeat(np.eye(4)[None, :, :], n, axis=0)
  integrated[:, 0, 3] = dx * np.arange(n)
  integrated[:, 2, 3] = dz * np.arange(n)
  gps = integrated.copy()
  gps[:, 0, 3] += gps_dx * np.arange(n)
  return Motion(gps, integrated, np.zeros(n), np.zeros(n), np.zeros(n))


def series(values):
  return np.array([[t, 1., x, 1.5, 10.] for t, x in enumerate(values)])


def run(values, pose):
  return {pred.method: pred for pred in predictions(values, pose)}


class TestMotionProjection(unittest.TestCase):
  def test_box_bottom_round_trip_including_translation(self):
    p2 = np.array([[100., 0., 5., 2.], [0., 100., 10., 5.], [0., 0., 1., .5]])
    rows = [np.empty((0, 6)), np.array([[1., 10., 12., 20., 32., .9]])]
    t, target, x, y, z = points(p2, rows)[0]
    self.assertEqual((t, target), (1., 1.))
    self.assertAlmostEqual(z, 8.)
    u, v, w = p2 @ np.array([x, y, z, 1.])
    np.testing.assert_allclose([u / w, v / w], [15., 32.])
    self.assertEqual(points(p2, rows[:1]).shape, (0, 5))

  def test_no_wrap_at_start_no_delivery_beyond_end(self):
    rows = series([0., 0., 0., 3.])
    for name, out in run(rows, trajectory(4)).items():
      self.assertEqual(out.frame.tolist(), [0, 1, 2, 3] if name == "now" else [2, 3])
      self.assertEqual(out.index.tolist(), list(range(len(out.frame))))
    for out in predictions(np.empty((0, 5)), trajectory(1)):
      self.assertEqual(out.xz.shape, (0, 2))
      self.assertFalse(out.selected.any())

  def test_static_world_target_is_stationary_after_compensation(self):
    rows = series(2. - .2 * np.arange(8))
    rows[:, 4] = 22. - .5 * np.arange(8)
    results = run(rows, trajectory(8, dx=.2, dz=.5))
    for name in ("gps", "integrated", "trend", "either"):
      np.testing.assert_allclose(results[name].xz, rows[2:, [2, 4]])
    self.assertFalse(results["stale"].selected[3])
    self.assertTrue(results["integrated"].selected[3])

  def test_pose_input_and_lateral_direction_are_distinct(self):
    r = run(series([2., 1.8, 1.6, 1.4, 1.2, 1.]), trajectory(6, gps_dx=.3))
    self.assertAlmostEqual(r["gps"].xz[0, 0], 1.4)
    self.assertAlmostEqual(r["integrated"].xz[0, 0], 2.)
    np.testing.assert_allclose(r["trend"].xz[:, 0], [2., 1.8, 1.2, 1.])
    self.assertTrue(r["either"].selected[-1])
    self.assertFalse(r["integrated"].selected[-1])
    leaving = run(series([.6, .9, 1.1]), trajectory(5))
    self.assertTrue(leaving["either"].selected[-1])
    self.assertFalse(leaving["trend"].selected[-1])
    self.assertAlmostEqual(leaving["trend"].xz[-1, 0], 1.6)

  def test_gaps_id_changes_and_speed_limit(self):
    rows = series([8., 4., 2., 1.])
    result = run(rows, trajectory(6))
    self.assertAlmostEqual(result["trend"].xz[2, 0], 1.5)
    gap = run(rows[[0, 1, 3]], trajectory(6))
    self.assertEqual(gap["trend"].xz[-1, 0], 1.)
    rows[2:, 1] = 2
    result = run(rows, trajectory(6))
    self.assertEqual(result["trend"].xz[-1, 0], 1.)

  def test_no_future_captures_or_poses(self):
    rows = series([2., 1.8, 1.6, 1.4, 1.2, 1., .8])
    prefix = run(rows[:3], trajectory(5, dx=.1))
    pose = trajectory(7, dx=.1)
    for poses in (pose.gps, pose.integrated):
      poses[5:, 0, 3] = 100.
    rows[3:, 2] = 50.
    full = run(rows, pose)
    for name, short in prefix.items():
      np.testing.assert_allclose(short.xz, full[name].xz[:3])
      np.testing.assert_array_equal(short.selected, full[name].selected[:3])

  def test_reject_invalid_measurements(self):
    data = series([0., 1.])
    for i, v in ((0, -1.), (0, 0.), (0, .5), (0, 2.), (1, 0.), (1, 2.5), (2, np.inf), (4, 0.)):
      invalid = data.copy()
      invalid[1, i] = v
      with self.assertRaises(ValueError):
        predictions(invalid, trajectory(2))
