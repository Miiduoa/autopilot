"""Bounded rounding hypotheses, sensor interventions and horizon checks."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import edge_support, lattice, lattice_report, lattice_swaps, moving_projection, view_camera, view_stream
from openpilot.tools.corolla_sil.test_view_camera import P2, PERSON
from openpilot.tools.corolla_sil.test_view_stream import world


def project(p2, boxes):
  rows = np.column_stack((np.arange(1, 1+len(boxes)), boxes, np.ones(len(boxes))))
  return moving_projection.points(p2, [rows])


class TestLattice(unittest.TestCase):
  def test_rectified_bounds_match_all_sixteen_edge_corners(self):
    p2 = np.array([[711., 0., 611., 46.], [0., 718., 169., -.008], [0., 0., 1., .0027]])
    boxes = np.array([[638., 120., 682., 213.], [470., 97., 550., 262.], [570., 122., 652., 190.]])
    for pitch in (1, 2):
      actual = lattice.bounds(project(p2, boxes), p2, pitch)
      corners = [project(p2, boxes+np.array(delta)*pitch*.5)[:, 2] for delta in product((-1., 1.), repeat=4)]
      np.testing.assert_allclose(actual, [np.min(corners, axis=0), np.max(corners, axis=0)], rtol=0., atol=1e-12)

  def test_envelope_is_additive_and_keeps_depth(self):
    cloud = np.array([[0., i+1, x, 0., 10.] for i, x in enumerate((1.19, 1.24, -1.24, -1.8, 1.8))])
    source = cloud.copy()
    motion = view_stream.motion([np.eye(4)])
    check = edge_support.predict(cloud, motion, P2, 0)
    result = lattice.Envelope(1)(cloud, motion, P2, start=0)
    np.testing.assert_array_equal(check.selected, [True, False, False, False, False])
    np.testing.assert_array_equal(result.selected, [True, True, True, False, False])
    np.testing.assert_array_equal(result.base.reference.z, check.base.reference.z)
    np.testing.assert_array_equal(cloud, source)

  def test_empty_then_reacquired(self):
    poses = [np.eye(4)]*3
    empty = np.empty((0, 5))
    point = np.array([[2., 1., 1.24, 0., 10.]])
    self.assertEqual(view_stream.predict([empty], poses, P2, forecast=lattice.Envelope(1)), ())
    self.assertEqual(view_stream.predict([empty, empty, point], poses, P2), ())
    self.assertEqual(view_stream.predict([empty, empty, point], poses, P2, forecast=lattice.Envelope(1)), (10.,))

  def test_unknown_pitch_or_nonphysical_projection(self):
    for pitch in (True, 0, 3, -1):
      with self.assertRaises(ValueError):
        lattice.bounds(np.empty((0, 5)), P2, pitch)
    for z in (0., -1., 1e8, np.nan):
      with self.assertRaises(ValueError):
        lattice.bounds(np.array([[0., 1., .4, 0., z]]), P2, 2)
    with self.assertRaises(ValueError):
      lattice.bounds(np.empty((0, 5)), np.zeros((3, 4)), 1)

  def test_requires_axial_motion(self):
    for i, j in ((0, 3), (1, 3), (0, 2)):
      pose = np.eye(4)
      pose[i, j] = .1
      with self.assertRaises(ValueError):
        lattice.Envelope(2)(np.empty((0, 5)), view_stream.motion([np.eye(4), pose]), P2, start=0)

  def test_edit_one_edge_and_reverse(self):
    boxes = np.array([[20., 15., 48., 64.], [642., 170., 670., 234.]])
    before = view_camera.SensorFrame(boxes.copy(), 2, 0, 0)
    for edge, dx, dy in (("left", 1, 0), ("top", 0, 1), ("both", 1, 1)):
      image = lattice_swaps.edit(before, 2, edge)
      np.testing.assert_array_equal(image.boxes[0], boxes[0])
      np.testing.assert_array_equal(image.boxes[1], [642+dx, 170+dy, 670, 234])
      np.testing.assert_array_equal(before.boxes, boxes)
    after = lattice_swaps.edit(before, 2, "both")
    np.testing.assert_array_equal(lattice_swaps.edit(after, 1, "both").boxes, boxes)

  def test_unmatched_or_ambiguous_intervention_rejected(self):
    for n in (0, 2):
      image = view_camera.SensorFrame(np.tile([643., 171., 670., 234.], (n, 1)), n, 0, 0)
      with self.assertRaises(ValueError):
        lattice_swaps.edit(image, 1, "both")

  def test_sampling_shift_preserves_boundary_and_calibration(self):
    scene = world()
    original = lattice.camera(scene, 2)
    for axis in lattice_swaps.PHASES.values():
      cam = lattice_swaps.shifted(scene, axis)
      for i, (edges, rays, standard) in enumerate(((cam.x, cam.u, original.x), (cam.y, cam.v, original.y))):
        self.assertEqual((edges[0], edges[-1]), (0, standard[-1]))
        self.assertEqual(edges[1], 2-axis[i])
        self.assertTrue(np.isin(np.diff(edges), (1, 2)).all())
        np.testing.assert_allclose(P2[i, i]*rays+P2[i, 2], (edges[:-1]+edges[1:])*.5)

  def test_intervention_schedule(self):
    scene = world()
    scene.actors[0] = view_camera.actors([(.13, *PERSON[1:])])
    sensor = lattice_swaps.Switch(scene, "1221")
    views = {n: lattice.camera(scene, n).observe(scene.actors[0], np.eye(4), 1) for n in (1, 2)}
    self.assertFalse(np.array_equal(views[1].boxes, views[2].boxes))
    for p in (1, 2, 2, 1, 1, 1):
      frame = sensor.observe(scene.actors[0], np.eye(4), 1, .5)
      np.testing.assert_array_equal(frame.boxes, views[p].boxes)

  def test_near_miss_offsets_exclude_braking_review(self):
    control = {"contact_mask": "0"*25, "gps_contact_mask": "0"*25}
    self.assertTrue(lattice_report.clear(control))
    self.assertFalse(lattice_report.clear(dict(control, gps_contact_mask="0"*24+"1")))
    with self.assertRaises(ValueError):
      lattice_report.clear(dict(control, contact_mask="0"*24))
