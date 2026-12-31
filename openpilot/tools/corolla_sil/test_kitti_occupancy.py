"""Synthetic occupancy checks without image files, inference or control software."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.kitti_labels import Sequence
from openpilot.tools.corolla_sil.kitti_occupancy import context, in_band, score

P2 = np.array([[100., 0., 50., 0.], [0., 100., 30., 0.], [0., 0., 1., 0.]])


def truth(t, pid, u=50., z=10., bottom=50.):
  return [t, pid, u - 4, bottom - 17, u + 4, bottom, (u - 50.) * z / 100., 1.65, z, 0, 0]


def box(u=50., bottom=50., tid=1):
  return [tid, u - 4, bottom - 17, u + 4, bottom, .8]


def measure(people, inputs, other=""):
  n = len(inputs)
  seq = Sequence(P2, n, np.asarray(people, dtype=float).reshape(-1, 11))
  obs = [np.asarray(rows, dtype=float).reshape(-1, 6) for rows in inputs]
  return score(seq, obs, context(other, n), height=60)


class TestKittiOccupancy(unittest.TestCase):
  def test_nominal_bounds(self):
    points = np.array([[-1.2, 20.], [1.2, .01], [-1.201, 10.], [0., 20.01], [0., 0.], [0., -1.], [np.nan, 1.]])
    np.testing.assert_array_equal(in_band(points), [True, True, False, False, False, False, False])

  def test_multi_person_warning_requires_correct_assignment(self):
    people = [truth(0, 0, 40.), truth(0, 1, 60., bottom=59.), truth(1, 0, 40.), truth(1, 1, 60.), truth(2, 0, 40.), truth(3, 0, 40.)]
    inputs = [[box(40.)], [box(40.), box(60., tid=2)], [box(60.)], []]
    r = measure(people, inputs)
    self.assertEqual((r["occupied_frames"], r["person_frames"], r["people"]), (4, 6, 2))
    self.assertEqual((r["warned_occupied_frames"], r["missed_frames"], r["wrong_only_frames"]), (3, 1, 1))
    self.assertEqual((r["correct_frames"], r["all_covered_frames"], r["covered_person_frames"], r["covered_people"]), (2, 1, 3, 2))
    self.assertEqual((r["bottom_person_frames"], r["bottom_covered"], r["extra_frames"]), (1, 0, 0))

  def test_both_positions_must_be_in_band_even_at_perfect_iou(self):
    # Frame 0 has an overestimated distance. Frame 1 has an out-of-band GT.
    far = box()
    far[2] = 42.
    short = truth(0, 1)
    short[3] = 42.
    r = measure([short, truth(1, 1, z=21.)], [[far], [box()]])
    self.assertEqual((r["occupied_frames"], r["warning_frames"], r["missed_frames"], r["extra_frames"]), (1, 1, 1, 1))
    self.assertEqual((r["covered_person_frames"], r["no_source_match_frames"]), (0, 0))

  def test_delayed_frames_include_cold_start_and_drop_undelivered_tail(self):
    people = [truth(t, 0) for t in range(5)]
    r = measure(people, [[box()], [], [], [box()], [box()]])
    self.assertEqual((r["latency_ms"], r["lag_frames"], r["occupied_frames"]), (150, 2, 5))
    self.assertEqual((r["warning_frames"], r["delayed_warning_frames"], r["delayed_missed_frames"]), (3, 1, 4))
    self.assertEqual((r["delayed_correct_frames"], r["delayed_same_box_id_person_frames"]), (1, 1))
    self.assertEqual(measure([truth(0, 0)], [[box()]])["delayed_warning_frames"], 0)

  def test_stale_box_can_match_a_different_person(self):
    r = measure([truth(0, 0), truth(2, 1)], [[box()], [], []])
    self.assertEqual((r["delayed_correct_frames"], r["delayed_covered_person_frames"]), (1, 1))
    self.assertEqual((r["delayed_source_id_person_frames"], r["delayed_same_box_id_person_frames"]), (0, 0))
    # Same identity, moved enough that the uncorrected rectangle no longer matches.
    moved = measure([truth(0, 0, 40.), truth(1, 0), truth(2, 0, 60.)], [[box(40.)], [], []])
    self.assertEqual((moved["delayed_correct_frames"], moved["delayed_wrong_only_frames"]), (0, 1))
    self.assertEqual((moved["delayed_source_id_person_frames"], moved["delayed_same_box_id_person_frames"]), (1, 0))

  def test_no_matches_needed_to_issue_warning_and_context_is_concurrent(self):
    def label(t, kind, x=0.):
      return f"{t} 1 {kind} 0 0 0 0 0 10 20 1 1 1 {x} 1.65 15 0"

    other = "\n".join((label(0, "DontCare"), label(0, "Car", 1.21), label(1, "Cyclist"), label(2, "Cyclist"), label(2, "Van")))
    r = measure([], [[box()], [box()], [box()]], other)
    self.assertEqual((r["occupied_frames"], r["all_covered_frames"], r["no_source_match_frames"]), (0, 0, 3))
    self.assertEqual((r["extra_frames"], r["extra_cyclist"], r["extra_other"], r["extra_any_typed"]), (3, 2, 1, 2))
    self.assertEqual((r["delayed_extra_frames"], r["delayed_extra_cyclist"], r["delayed_extra_other"], r["delayed_extra_any_typed"]), (1, 1, 1, 1))

  def test_reject_incomplete_timelines(self):
    seq = Sequence(P2, 2, np.empty((0, 11)))
    with self.assertRaises(ValueError):
      score(seq, [np.empty((0, 6))], context("", 2), 60)
    with self.assertRaises(ValueError):
      context("2 1 Car 0 0 0 0 0 10 20 1 1 1 1 1 15 0", 2)
