"""Retrospective checks of the fixed-axis crossing negatives, without a vehicle simulation."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_negative as negative
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestNegativeGeometry(unittest.TestCase):
  def test_minimum_is_not_depth_limited_and_other_people_do_not_count_twice(self):
    poses = np.tile(np.eye(4), (36, 1, 1))
    poses[3:, 0, 3] = 5.
    poses[35, 0, 3] = 4.
    gt = np.zeros((36, 11))
    gt[:33, 0] = np.arange(3, 36)
    gt[:33, 1] = 7
    gt[:33, 6] = 2.
    gt[:33, 8] = 20.
    gt[32, 8] = 36.
    gt[33:, 0] = [3, 3, 4]
    gt[33:, 1] = [4, 6, 4]
    gt[33:, 6] = [1.2, -1.2, 0.]
    gt[33:, 8] = [35., 20., 0.]
    result = negative.geometry(gt, poses, 3, 7)
    self.assertEqual(result, {"min_abs_x_m": 1., "inside_frames": 0, "other_frames": 1, "other_people": "4+6"})
    with self.assertRaises(ValueError):
      negative.geometry(gt[1:], poses, 3, 7)

  def test_substituted_depth_preserves_projection_in_translated_camera(self):
    p2 = np.array([[700., 0., 500., 100.], [0., 701., 350., 6.], [0., 0., 1., .1]])
    xyz = np.array([[2., .5, 30.], [-4., 1., 10.]])
    desired = np.array([15., 18.])
    adjusted = negative.at_depth(p2, xyz, desired)
    np.testing.assert_allclose(adjusted[:, 2], desired)

    def project(points):
      ray = points @ p2[:, :3].T + p2[:, 3]
      return ray[:, :2] / ray[:, 2:]

    np.testing.assert_allclose(project(adjusted), project(xyz))

  def test_history_fit_is_unclipped(self):
    np.testing.assert_allclose(negative.fit(np.array([10., 9.6, 9.2, 8.8])), [-4., -4.])
    with self.assertRaises(ValueError):
      negative.fit(np.zeros(2))

  def test_receipt_cutoff_and_changed_identity(self):
    frames = np.array([4, 5, 6, 33, 34, 35])
    people = np.array([7, -1, 7, 2, 3, 3])
    histories = [(0,), (0, 1), (0, 1, 2), (3,), (3, 4), (3, 4, 5)]
    original = np.array([True, False, False, True, False, False])
    confirmed = np.array([True, False, True, True, True, True])
    result = negative.reports(frames, people, histories, original, ~original, confirmed, 4)
    self.assertEqual(result, {"original_at_start": "4=7", "later_extra": "5=-1 6=7 34=3",
                              "later_confirmed": "6=7 34=3", "mixed_histories": "34=2/3"})


class TestNegativeEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    rows = read("crossing_negative")
    cls.by_start = {(int(r["seq"]), int(r["start"])): r for r in rows}
    if len(rows) != len(cls.by_start):
      raise ValueError("Repeated capture")

  def test_all_complete_negatives_and_uniqueness(self):
    stress = {(int(r["seq"]), int(r["start"])) for r in read("crossing_stress") if int(r["negative"])}
    self.assertEqual(stress, set(self.by_start))
    self.assertEqual(len({(r["seq"], r["person"]) for r in self.by_start.values()}), 3)
    minima = {(2, 87): 4.265, (2, 125): 5.151, (2, 127): 5.148, (2, 151): 5.177, (13, 238): 5.514, (14, 7): 8.947}
    self.assertEqual(stress, set(minima))
    for key, r in self.by_start.items():
      self.assertAlmostEqual(float(r["integrated_min_abs_x_m"]), minima[key], delta=.00051)
      self.assertGreater(float(r["gps_min_abs_x_m"]), 4.)
      for pose in ("integrated", "gps"):
        self.assertEqual(r[f"{pose}_inside_frames"], "0")
        self.assertEqual(r[f"{pose}_other_people"], "42" if key == (13, 238) else "")
      self.assertLess(abs(float(r["depth_substituted_vx"])), .3)
      self.assertLess(abs(float(r["label_vx"])), .3)

  def test_unmatched_history_and_later_confirmations(self):
    for frame in (125, 127, 151):
      row = self.by_start[2, frame]
      self.assertEqual(row["history_ids"], "3 3 3 3 3 3")
      self.assertGreater(float(row["vx"]), 1.)
      self.assertLess(float(row["label_vx"]), 0.)
    crowd = self.by_start[13, 238]
    self.assertEqual((crowd["integrated_other_frames"], crowd["gps_other_frames"]), ("12", "10"))
    self.assertEqual(crowd["original_at_start"], "238=42")
    self.assertEqual(crowd["mixed_histories"], "255=47/47/47/47/46/46")
    self.assertEqual(crowd["later_confirmed"], "260=45 268=65")
    side = self.by_start[14, 7]
    self.assertEqual((side["history_ids"], side["matched_suffix"]), ("-1 1 1 1 1 1", "5"))
    self.assertEqual(float(side["vx"]), -2.5)
    self.assertLess(abs(float(side["suffix_vx"])), .1)
    self.assertEqual(side["later_extra"], "18=-1 26=2 28=2 30=2 31=2")
    self.assertEqual(side["later_confirmed"], "31=2")
    self.assertIn("31=-1/2/2/1/2/2", side["mixed_histories"])
