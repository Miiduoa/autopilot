"""Selection, synthetic warm-up and adverse speed differences in desktop replays."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_stress as stress
from openpilot.tools.corolla_sil.moving_replay import Window
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestAnchors(unittest.TestCase):
  def test_filter_before_spreading_and_preserve_overlapping_negatives(self):
    speeds = np.ones(150)
    speeds[0], speeds[117] = .4999, .5
    self.assertEqual(stress.anchors([118, 117, 0, 116], [0, 117, 118], speeds), [117])
    self.assertEqual(stress.anchors([1, 2, 34, 35, 36, 67, 68, 69, 69], [35, 36], speeds), [1, 35, 36, 69])

  def test_shift_both_label_sets_and_pose_without_mutation(self):
    gt = np.zeros((2, 11))
    gt[:, 0] = [0., 32.]
    gt[:, 8] = [6., 11.]
    gps = gt.copy()
    gps[-1, 8] = 10.
    poses = np.repeat(np.eye(4)[None], 33, axis=0)
    poses[:, 2, 3] = np.arange(33)
    scene = Window(1, 5, 37, 10., poses, gt, gps)
    aligned = stress.align(scene, 10.)
    self.assertEqual((aligned.start, aligned.end), (0, 42))
    for track in (aligned.gt, aligned.gps_gt):
      np.testing.assert_array_equal(track[:, 0], [10., 42.])
    np.testing.assert_array_equal(aligned.gt[:, 8], [16., 21.])
    np.testing.assert_array_equal(aligned.gps_gt[:, 8], [16., 20.])
    np.testing.assert_array_equal(aligned.poses[:, 2, 3], np.arange(43))
    self.assertEqual((scene.gt[0, 0], scene.gps_gt[-1, 8], scene.poses[0, 2, 3]), (0., 10., 0.))


class TestStressEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.selection = read("crossing_selection")
    cls.rows = read("crossing_stress")

  def test_selection_reconciles_with_original_19_clips(self):
    proposed = [row for row in read("crossing_other") if row["method"] == "proposed"]
    for r, p in zip(self.selection, proposed, strict=True):
      self.assertEqual((r["seq"], r["extra"]), (p["seq"], p["exclusive"]))
      self.assertLessEqual(int(r["starts"]), int(r["eligible_frames"]))
      self.assertLessEqual(sum(int(r[k]) for k in ("eligible_frames", "slow", "short")), int(r["extra"]))
    keys = ("extra", "negative", "slow", "short", "eligible_frames", "starts", "negative_included")
    self.assertEqual([sum(int(r[k]) for r in self.selection) for k in keys], [261, 80, 166, 6, 81, 17, 6])

  def test_each_plant_and_capture_has_four_arms(self):
    baseline = [r for r in self.rows if r["method"] == "original"]
    self.assertEqual(Counter(r["seq"] for r in baseline), Counter({r["seq"]: 2*int(r["starts"]) for r in self.selection}))
    self.assertEqual(sum(int(r["negative"]) for r in baseline), 12)
    keys = ("seq", "start", "plant", "negative", "extra", "initial_kph", "capture_kph", "distinct")
    for i in range(0, len(self.rows), 4):
      case = self.rows[i:i+4]
      self.assertEqual([r["method"] for r in case], ["original", "first", "extended", "confirmed"])
      self.assertEqual(len({tuple(r[k] for k in keys) for r in case}), 1)
      self.assertEqual([r["same_as_first"] for r in case if r["method"] != "extended"], ["False", "True", "False"])
      self.assertIn(int(case[0]["distinct"]), (2, 3, 4))
    self.assertEqual(Counter((r["seq"], r["start"]) for r in baseline if r["plant"] == "nominal"),
                     Counter((r["seq"], r["start"]) for r in baseline if r["plant"] == "slow"))

  def test_shared_clock_differences_are_not_speed_drops(self):
    for row in self.rows:
      loss = float(row["speed_loss_kph"])
      self.assertAlmostEqual(float(row["original_at_difference_kph"]) - float(row["at_difference_kph"]), loss, delta=1.6e-5)
      self.assertTrue(1. <= float(row["max_difference_s"]) <= 4.2)
      self.assertGreaterEqual(float(row["largest_drop_kph"]), 0.)
    biggest = max(self.rows, key=lambda r: float(r["speed_loss_kph"]))
    self.assertEqual((biggest["seq"], biggest["start"], biggest["plant"], biggest["method"]), ("14", "7", "nominal", "extended"))
    self.assertEqual((biggest["speed_loss_kph"], biggest["largest_drop_kph"]), ("17.82987", "1.04882"))

  def test_persisting_decelerations_and_changes_after_confirmation(self):
    base = self.rows[::4]
    self.assertEqual(sum(int(r["distinct"]) for r in base), 116)
    self.assertTrue(all(not r["contact_id"] and not r["stop_s"] and r["gps_contact"] == "False" for r in self.rows))
    for method, loss, negative, peaks in (("original", 0, 0, 6), ("first", 26, 10, 6), ("extended", 28, 10, 8), ("confirmed", 14, 2, 8)):
      arm = [r for r in self.rows if r["method"] == method]
      changed = [r for r in arm if float(r["speed_loss_kph"]) >= .5]
      self.assertEqual((len(changed), sum(int(r["negative"]) for r in changed)), (loss, negative))
      self.assertEqual(sum(float(r["peak_decel"]) >= 2 for r in arm), peaks)
    checked = [r for r in self.rows if r["method"] == "confirmed"]
    affected = [r for r in checked if r["negative"] == "1" and float(r["speed_loss_kph"]) > 0.]
    self.assertEqual([(r["seq"], r["start"], float(r["largest_drop_kph"])) for r in affected], [("14", "7", 0.)]*2)
    worst = max(checked, key=lambda r: float(r["speed_loss_kph"]))
    self.assertEqual((worst["seq"], worst["start"], worst["speed_loss_kph"]), ("13", "93", "10.09511"))
