"""Geometry, timestamps and safety of the desktop-only replay driver."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.kitti_motion import Motion
from openpilot.tools.corolla_sil.moving_projection import Prediction, anticipate, predictions
from openpilot.tools.corolla_sil.moving_replay import evaluate, schedule, window


def motion(n=20):
  poses = np.repeat(np.eye(4)[None], n, axis=0)
  poses[:, 2, 3] = np.arange(n, dtype=float)
  gps = poses.copy()
  gps[:, 0, 3] = np.arange(n, dtype=float) / 10.
  return Motion(gps, poses, np.full(n, 10.), np.ones(n), np.ones(n))


def captures():
  return np.array([[1., 2., 1., 1.5, 5.], [2., 1., 0., 1.5, 10.], [2., 2., 1., 1.5, 4.], [5., 2., 1., 1.5, 1.]])


class TestMovingReplay(unittest.TestCase):
  def test_back_to_window_start_including_endpoint(self):
    gt = np.zeros((6, 11))
    gt[:, 0] = np.arange(6)
    gt[:, 8] = 10. - gt[:, 0]
    scene = window(15, 2, 4, gt, motion())
    np.testing.assert_allclose(scene.gt[:, 8], [8., 8., 8.])
    np.testing.assert_allclose(scene.gps_gt[:, 6], [0., .1, .2])
    np.testing.assert_array_equal(scene.gt[:, 0], [0., 1., 2.])
    self.assertEqual(gt[-1, 8], 5.)
    self.assertEqual(scene.speed, 10.)
    with self.assertRaises(ValueError):
      window(15, 2, 20, gt, motion())

  def test_schedule_capture_age_bumper_and_replacement(self):
    pose = motion()
    scene = window(15, 2, 10, np.empty((0, 11)), pose)
    rows = captures()
    stale = predictions(rows, pose)[1]
    lines = schedule(2, scene.poses, rows, stale, 3)
    # t=1 capture excluded, t=2 delivered at 4, t=5 at 7.
    self.assertEqual(lines[:2], ((), ()))
    np.testing.assert_allclose(lines[2:5], [[2.2, 8.2]] * 3)
    np.testing.assert_allclose(lines[5:], [[2.2]] * 4)
    direct = schedule(2, scene.poses, rows, stale, 0)
    self.assertEqual([i for i, frame in enumerate(direct) if frame], [2, 5])

  def test_earlier_window_cannot_use_precapture_alerts(self):
    scene = window(15, 0, 10, np.empty((0, 11)), motion())
    bad = Prediction("future", np.array([0]), np.array([0]), np.zeros((1, 2)), np.array([True]))
    with self.assertRaises(ValueError):
      schedule(0, scene.poses, captures(), bad, 0)
    with self.assertRaises(ValueError):
      schedule(0, scene.poses, captures(), bad, -1)

  def test_swept_alert_catches_a_complete_crossing(self):
    rows = np.array([[i, 4., 2.7 - .25 * i, 1.5, 30.] for i in range(3)])
    out = predictions(rows, motion())
    far, cross = anticipate(out)
    self.assertFalse(far.selected.any())
    self.assertEqual(cross.selected.tolist(), [False, False, True])
    self.assertGreater(cross.xz[-1, 0], 1.2)
    self.assertLess(cross.xz[-1, 0] - 1.5 * 2.5, -1.2)
    rows[:, 4] += 10.
    self.assertFalse(anticipate(predictions(rows, motion()))[1].selected.any())

  def test_depth_extension_and_consistency(self):
    rows = np.array([[0., 4., 0., 1.5, 37.], [1., 4., 0., 1.5, 37.01]])
    forecast = predictions(rows, motion())
    self.assertFalse(forecast[-1].selected.any())
    far, cross = anticipate(forecast)
    self.assertEqual(far.selected.tolist(), [True, False])
    self.assertEqual(cross.selected.tolist(), [True, False])
    # Arrays in the generated forecasts can share indices. Make an explicitly bad copy.
    invalid = Prediction("trend", far.index, far.frame + 1, far.xz, far.selected)
    with self.assertRaises(ValueError):
      anticipate([*forecast, invalid])

  def test_end_to_end_desktop_and_first_contact_truncation(self):
    data = np.zeros((16, 11))
    data[:, 0] = np.arange(16)
    data[:, 8] = 5.
    # Camera keeps moving away from its initial position. Hold the synthetic person fixed.
    pose = motion()
    pose.integrated[:, 2, 3] = 0.
    scene = window(15, 0, 15, data, pose)
    result = evaluate(scene, ((),) * 16, "nominal")
    self.assertTrue(result["contact"])
    self.assertFalse(result["gps_contact"])
    self.assertAlmostEqual(result["end_front"], 4.7)
    self.assertAlmostEqual(result["advanced_m"], 3.2)
    self.assertEqual(result["frames_scored"], 4)
    self.assertIsNone(result["terminal_stop"])
    self.assertIsNone(result["alert_s"])
