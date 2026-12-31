"""Synthetic identity, delayed-coverage and no-label leakage checks."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.kitti_band import Band
from openpilot.tools.corolla_sil.kitti_labels import Sequence
from openpilot.tools.corolla_sil.kitti_motion import Motion
from openpilot.tools.corolla_sil.moving_eval import evaluate, identity, owners, reference
from openpilot.tools.corolla_sil.moving_projection import points, predictions

P2 = np.array([[100., 0., 20., 0.], [0., 100., 10., 0.], [0., 0., 1., 0.]])
BOX = [1., 15., 10., 25., 27., .9]


def person(i, pid, x=0.):
  return [i, pid, *BOX[1:5], x, 1.70, 10., 0., 0.]


def fixture(people, n=4):
  poses = np.repeat(np.eye(4)[None, :, :], n, axis=0)
  seq = Sequence(P2, n, np.array(people, float).reshape(-1, 11))
  motion = Motion(poses, poses, np.arange(n, dtype=float), np.zeros(n), np.zeros(n))
  mask = np.zeros((n, 3), dtype=bool)
  for row in people:
    mask[row[0], 0] |= abs(row[6]) <= 1.20
  band = Band(mask, mask.copy(), mask[:, 0], mask[:, 0], mask[:, 0], ~mask[:, 0], mask.copy())
  return seq, motion, band


class TestWarningCoverage(unittest.TestCase):
  def test_single_owner_and_capture_order(self):
    seq, _, _ = fixture([person(0, 0), person(1, 1)])
    boxes = [np.array([[2., *BOX[1:-1], .7], BOX]), np.array([BOX]), np.empty((0, 6)), np.array([BOX])]
    np.testing.assert_array_equal(owners(seq, boxes), [-1, 0, 1, -1])

  def test_old_box_cannot_gain_credit_for_a_different_person(self):
    seq, motion, band = fixture([person(0, 0), person(2, 1)])
    boxes = [np.array([BOX])] * 4
    counts, policies, events = evaluate(15, "square", seq, motion, band, boxes)
    stale = next(row for row in counts if row["method"] == "stale")
    self.assertEqual((stale["matched"], stale["alive"], stale["wrong_only"], stale["covered_people"]), (1, 0, 1, 0))
    timing = next(row for row in policies if row["hold"] == 0 and row["method"] == "stale")
    self.assertEqual((timing["covered"], timing["missed"], timing["extra"], timing["extra_unannotated"]), (1, 1, 1, 1))
    second = next(row for row in events if row["start"] == 2 and row["hold"] == 0 and row["method"] == "stale")
    self.assertEqual((second["lag"], second["direct_correct"]), (0, 0))

  def test_stale_owner_may_enter_path_without_being_inside_at_capture(self):
    seq, motion, _ = fixture([person(0, 0, 2.), person(1, 0, 1.5), person(2, 0)])
    boxes = [np.array([BOX])] + [np.empty((0, 6))] * 3
    projected = predictions(points(P2, boxes), motion)
    now, _, _ = identity(seq, projected[0], owners(seq, boxes))
    stale, _, _ = identity(seq, projected[1], owners(seq, boxes))
    self.assertEqual(now["covered_people"], 0)
    self.assertEqual(stale["covered_people"], 1)
    self.assertEqual(stale["inside_abs_x_m"], 0.)

  def test_label_control_and_empty_scene(self):
    for rows in ([], [person(i, 1) for i in (0, 1)]):
      seq, motion, band = fixture(rows)
      counts, policies, _ = evaluate(15, "labels", seq, motion, band, None)
      self.assertEqual(counts[0]["all_covered"], len(rows))
      self.assertEqual((policies[0]["missed"], policies[0]["extra"]), (0, 0))
      self.assertEqual(len(policies), 18)
      self.assertTrue(all(p["alerts"] == len(rows) for p in policies))

  def test_held_interval_is_not_attributed_to_a_new_detection(self):
    seq, motion, band = fixture([person(i, 1) for i in range(4)])
    boxes = [np.array([BOX])] + [np.empty((0, 6))] * 3
    _, _, events = evaluate(15, "square", seq, motion, band, boxes)
    row = next(r for r in events if r["hold"] == 3 and r["method"] == "now")
    self.assertEqual((row["covered"], row["held_only"], row["direct_correct"]), (4, 3, 1))

  def test_raw_reference_threshold_and_empty_frames(self):
    seq, _, _ = fixture([])
    raw = np.array([[t, *BOX[1:5], s] for t, s in ((0, .999), (1, 1.), (3, 2.))])
    tracks = reference(seq, raw)
    self.assertEqual([len(t) for t in tracks], [0, 1, 0, 1])
    self.assertNotEqual(tracks[1][0, 0], tracks[3][0, 0])
