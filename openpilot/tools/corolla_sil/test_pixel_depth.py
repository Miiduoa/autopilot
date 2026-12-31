"""Pure geometry tests plus false-alert denominators and causal delivery checks."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import pixel_depth as pd, pixel_evidence as pe, pixel_replay as pr, view_camera
from openpilot.tools.corolla_sil.kitti_labels import Sequence
from openpilot.tools.corolla_sil.view_camera import actors


def calibration():
  left = np.array([[721., 0., 600., 44.], [0., 721., 180., -.5], [0., 0., 1., .002]])
  right = left.copy()
  right[:, 3] = [-337., 1., .005]
  return left, right


def grid():
  return np.zeros((len(pd.X), len(pd.Z)), dtype="f")


class TestSurface(unittest.TestCase):
  def test_offset_triangulation(self):
    left, right = calibration()
    for x, y, z in [(1.1, .85, 4.), (-.5, -.1, 14.), (0., 1., 20.)]:
      a, b = (p @ np.array([x, y, z, 1.]) for p in (left, right))
      u, v = a[:2]/a[2]
      observed = pd.xyz(np.array([u]), np.array([v]), np.array([u-b[0]/b[2]]), left, right)
      np.testing.assert_allclose(np.ravel(observed), [x, y, z], atol=1e-12)

  def test_swapped_views_and_nonpositive(self):
    left, right = calibration()
    for a, b, disp in [(right, left, 1.), (left, right, 0.), (left, right, -1.)]:
      with self.assertRaises(ValueError):
        pd.xyz(np.zeros(1), np.zeros(1), np.array([disp]), a, b)

  def test_invalid_disparity_is_not_a_surface(self):
    image = np.full((24, 40), 15*16, dtype=np.int16)
    self.assertFalse(pd.surfaces(image, *calibration()).any())
    with self.assertRaises(ValueError):
      pd.surfaces(image.astype(float), *calibration())

  def test_weakest_height_band(self):
    x, z = np.zeros(6), np.full(6, 10.)
    y = np.array([0., .25, .5, .65, .9, 1.04])
    result = pd.support(x, y, z, 2000.)
    self.assertEqual(result.shape, (25, 69))
    self.assertEqual(result[12, 28], .05)
    self.assertEqual((result >= .05).sum(), 16)
    self.assertFalse(pd.support(x, y+.25, z, 2000.).any())

  def test_three_different_ranges_do_not_count(self):
    y = np.array([0., .4, .8])
    result = pd.support(np.zeros(3), y, np.array([4., 5., 6.]), 10.)
    self.assertFalse(result.any())

  def test_empty_or_impossible_inputs(self):
    x = np.zeros(0)
    np.testing.assert_array_equal(pd.support(x, x, x, 1.), grid())
    for args in [(x, np.ones(1), x, 1.), (x, x, x, 0.), (np.array([np.nan]), np.ones(1), np.ones(1), 1.)]:
      with self.assertRaises(ValueError):
        pd.support(*args)

  def test_grid_near_a_person_is_not_identity(self):
    targets = np.zeros((4, 11))
    targets[:, 6] = [-.21, .16, .67, .07]
    targets[:, 8] = [11., 9.4, 10., 15.]
    cloud = grid()
    cloud[12, 28] = .03
    np.testing.assert_array_equal(pe.landmarks(cloud, targets), [True, True, False, False])

  def test_single_match_cannot_explain_two_people(self):
    rows = np.array([[0., 0., 10., 20., .95]])
    truth = np.zeros((2, 11))
    truth[:, 2:6] = rows[0, :4]
    self.assertEqual(pe.matched(rows, truth).sum(), 1)
    self.assertFalse(pe.matched(rows[:0], truth).any())

  def test_negative_control_includes_car_overlap(self):
    self.assertFalse(pe.nearby(actors([])))
    self.assertTrue(pe.nearby(actors([(3., 1., 10., 1., 1., 4., 0., False)])))
    self.assertFalse(pe.nearby(actors([(3., 1., 10., 1., 1., 4., np.pi/2., False)])))

  def test_mask_without_future_information(self):
    signal = np.array([True, False, True, True, False, False, True])
    variants = pe.pulses(signal)
    np.testing.assert_array_equal(variants["two"], [0, 0, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(variants["recent"], [0, 0, 0, 1, 1, 0, 0])
    for end in range(1, len(signal)+1):
      for name, subset in pe.pulses(signal[:end]).items():
        np.testing.assert_array_equal(subset, variants[name][:end])

  def test_empty_frame_is_not_the_same_as_an_empty_region(self):
    people = np.zeros((1, 11))
    people[0, 6:9] = [5., 1., 10.]
    seq = Sequence(calibration()[0], 1, people)
    groups = [view_camera.actors([(5., 1., 10., 1., .5, .5, 0., True)])]
    _, _, row, _ = next(pe.frames(seq, type("Sample", (), {"speed": [.1]})(), groups, np.array([grid()]), []))
    self.assertEqual((row["positive"], row["empty"], row["no_ped"]), (0, 1, 0))

  def test_duration_and_boundaries(self):
    timeline = [(t, t != 3, {"frames": 1, "positive": 1, "empty": 0, "no_ped": 0}, {"any": False}) for t in range(6)]
    result = pe.summary(3, 1, "stopped", "any", timeline)
    self.assertEqual((result["frames"], result["longest_loss"]), (4, 2))
    self.assertIsNone(result["missed"])


class TestOverlay(unittest.TestCase):
  def test_raw_vs_simulated_path(self):
    g = grid()
    g[12, 28] = .04
    pose = np.eye(4)
    pose[0, 3], pose[2, 3] = 2., 4.
    np.testing.assert_allclose(pr.points(g, pose, True), [[2., 14.]])
    self.assertFalse(pr.seen(pr.points(g, pose, True), 0., True))
    self.assertTrue(pr.seen(pr.points(g, pose, False), 14., False))

  def test_passed_and_distant_candidates(self):
    for z in [5., 26.]:
      self.assertFalse(pr.seen(np.array([[0., z]]), 4., True))
    self.assertTrue(pr.seen(np.array([[1.2, 25.]]), 4., True))

  def test_cannot_invent_a_line(self):
    gate = pr.Retain(30)
    for tick in range(6):
      self.assertEqual(gate.step(tick, 0., (), tick%2 == 0), ())

  def test_precedence_and_expiry(self):
    gate = pr.Retain(1)
    original = [(8.,), (8.,), (), (6.,), (), (), (), (), ()]
    actual = [gate.step(i, 4., row, i in (2, 8)) for i, row in enumerate(original)]
    self.assertEqual(actual, [(8.,), (8.,), (8.,), (6.,), (6.,), (6.,), (), (), ()])

  def test_movement_cancels_immediately(self):
    gate = pr.Retain(30)
    for t in range(2):
      gate.step(t, 7., (8.,), False)
    self.assertEqual(gate.step(2, 7., (), True), (8.,))
    self.assertEqual(gate.step(3, 7.001, (), False), ())
    self.assertEqual(gate.step(4, 7.001, (), True), ())

  def test_duplicate_between_sensor_ticks(self):
    with self.assertRaises(ValueError):
      pr.Retain(0).step(1, 1., (), True)

  def test_outage_and_clear_are_distinct(self):
    scene = type("Scene", (), {"start": 0, "end": 45, "poses": np.repeat(np.eye(4)[None], 46, 0)})()
    data = np.zeros((2, 46, 25, 69), dtype="f")
    data[:, :, 12, 28] = .04
    for fault, mode, expected in [("clear", "one", [1, 1, 0]), ("common", "black", [1, 0, 1]), ("common", "one", [1, 1, 1])]:
      signal = pr.observations(scene, 4, fault, pr.SETTINGS[mode], data)
      self.assertEqual([len(signal[i]) for i in (3, 4, 44)], expected)


class TestSampling(unittest.TestCase):
  def test_area_of_downsampled_pixel(self):
    left, right = calibration()
    raw = np.zeros((136, 480), np.int16)
    raw[41:81, 251:254] = 19*16
    result = pd.surfaces(raw, left, right, scale=2)
    v, u = np.nonzero(raw)
    xyz = pd.xyz(u*2+96.5, v*2+98.5, np.full(len(u), 38.), left, right)
    self.assertGreater(result.max(), .003)
    np.testing.assert_allclose(result, pd.support(*xyz, 721.**2/4.))
    with self.assertRaises(ValueError):
      pd.surfaces(raw, left, right, scale=3)

  def test_time_alignment_is_not_padded_with_same_frame(self):
    scene = type("Scene", (), {"start": 20, "end": 22, "poses": np.repeat(np.eye(4)[None], 3, 0)})()
    data = np.zeros((2, 23, 25, 69), dtype="f")
    data[1, 20:22, 12, 28] = .04
    result = pr.observations(scene, 1, "unmarked", pr.SETTINGS["skew"], data)
    self.assertEqual([len(r) for r in result], [0, 1, 0])

  def test_rotation_sets_empty_control(self):
    box = [(2.6, 1., 7., 1.3, .6, 2.4, .7, False)]
    group = actors(box)
    self.assertTrue(pe.nearby(group))
    before = group.centers.copy()
    pe.nearby(group)
    np.testing.assert_array_equal(group.centers, before)

  def test_raw_evidence_can_be_for_another_target(self):
    cloud = grid()
    cloud[22, 14] = .08
    truth = np.zeros((1, 11))
    truth[0, 6:9] = [-1., 1., 6.5]
    self.assertTrue(cloud.max() >= pd.MIN_AREA)
    self.assertFalse(pe.landmarks(cloud, truth).any())
