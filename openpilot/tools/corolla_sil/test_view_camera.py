"""Synthetic ray casting, occlusion and camera-pose regression tests."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import view_camera as vc

P2 = np.array([[100., 0., 60., 0.], [0., 100., 40., 0.], [0., 0., 1., 0.]])
PERSON = (0., 1., 11., 2., 2., 2., 0., True)  # near face at 10 m projects to a 20-by-20 box


class TestCamera(unittest.TestCase):
  def setUp(self):
    self.camera = vc.Camera(P2, 120, 80)

  def observe(self, rows, height=1, fraction=.5):
    return self.camera.observe(vc.actors(rows), np.eye(4), height, fraction)

  def test_centered_subject_and_yaw(self):
    actor = vc.actors([PERSON])
    np.testing.assert_array_equal(actor.centers, [[0., 0., 11.]])
    np.testing.assert_array_equal(self.observe([PERSON], 20).boxes, [[50., 30., 70., 50.]])
    self.assertFalse(len(self.observe([PERSON], 21).boxes))
    wide = (0., 1., 11., 2., 2., 4., 0., True)
    np.testing.assert_array_equal(self.observe([wide]).boxes, [[40., 30., 80., 50.]])
    rotated = (*wide[:6], .5*np.pi, True)
    np.testing.assert_array_equal(self.observe([rotated]).boxes, [[48., 28., 72., 52.]])

  def test_near_plane_clips_rays_instead_of_using_behind_camera_corners(self):
    inside = (0., 1., .1, 2., 2., 2., 0., True)
    np.testing.assert_array_equal(self.observe([inside]).boxes, [[0., 0., 120., 80.]])
    behind = (0., 1., -3., *PERSON[3:])
    for rows in ([], [behind], [(100., *PERSON[1:])]):
      frame = self.observe(rows)
      self.assertEqual((frame.rendered, frame.hidden, frame.partial), (0, 0, 0))
      self.assertEqual(frame.boxes.shape, (0, 4))

  def test_parallel_rays_inside_outside_and_on_boundary(self):
    for x in (0., 1., -1., 1.1):
      ray = vc.intersect(np.zeros(1), np.zeros(1), np.eye(3), [x, 0., -11.], [1.]*3)
      self.assertEqual(ray.item(), 10. if abs(x) <= 1. else np.inf)

  def test_occlusion_uses_depth_and_union(self):
    closer = (0., 1., 6., *PERSON[3:-1], False)
    farther = (0., 2., 22., 4., 4., 4., 0., False)
    hidden = self.observe([PERSON, closer])
    self.assertEqual((hidden.rendered, hidden.hidden, len(hidden.boxes)), (1, 1, 0))
    np.testing.assert_array_equal(self.observe([PERSON, farther]).boxes, self.observe([PERSON]).boxes)
    left = (-1., *closer[1:])
    right = (1., *closer[1:])
    half = self.observe([left, PERSON, left])
    self.assertEqual((half.partial, half.hidden), (1, 0))
    np.testing.assert_array_equal(half.boxes, [[60., 30., 70., 50.]])
    self.assertEqual(self.observe([PERSON, left], fraction=.51).hidden, 1)
    self.assertEqual(self.observe([right, PERSON, left]).hidden, 1)

  def test_pedestrians_occlude_each_other_and_input_order_is_irrelevant(self):
    near = (0., 1., 6., *PERSON[3:])
    a, b = self.observe([PERSON, near]), self.observe([near, PERSON])
    self.assertEqual((a.rendered, a.hidden, len(a.boxes)), (2, 1, 1))
    np.testing.assert_array_equal(a.boxes, b.boxes)

  def test_camera_baseline_and_translation(self):
    matrix = P2.copy()
    matrix[0, 3] = -100.
    camera = vc.Camera(matrix, 120, 80)
    pose = np.eye(4)
    pose[0, 3] = 1.
    np.testing.assert_array_equal(camera.observe(vc.actors([PERSON]), pose, 20).boxes, self.observe([PERSON]).boxes)
    pose[2, 3] = -5.
    np.testing.assert_array_equal(camera.observe(vc.actors([PERSON]), pose, 20).boxes, [[40., 20., 80., 60.]])

  def test_last_odd_pixel_is_a_partial_sample_cell(self):
    camera = vc.Camera(P2, 121, 81)
    inside = vc.actors([(0., 1., .1, 2., 2., 2., 0., True)])
    np.testing.assert_array_equal(camera.observe(inside, np.eye(4), 1).boxes, [[0., 0., 121., 81.]])
    self.assertAlmostEqual(camera.v[-1], .405)

  def test_bad_inputs_never_emit_synthetic_boxes(self):
    for step in (0, -1, False, 1000):
      with self.assertRaises(ValueError):
        vc.Camera(P2, 120, 80, step)
    for h, frac in ((-1., .5), (np.nan, .5), (1., -1.), (1., 1.1)):
      with self.assertRaises(ValueError):
        self.observe([PERSON], h, frac)
    with self.assertRaises(ValueError):
      vc.actors([(0., 1., 6., -2., *PERSON[4:])])
