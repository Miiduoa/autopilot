"""Synthetic detections and annotations only. No KITTI files or model are needed."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import kitti_tracks as kt
from openpilot.tools.corolla_sil.kitti_labels import Sequence


def person(frame: int, pid: int, z=10., trunc=0, occ=0):
  return [frame, pid, 0, 0, 10, 20, 0, 1.65, z, trunc, occ]


def observations(*ids: int) -> np.ndarray:
  return np.array([[i, 0., 0., 10., 20., .8] for i in ids], dtype=float).reshape(-1, 6)


class TestAnonymousTracks(unittest.TestCase):
  def test_zero_based_cache_empty_frames_and_score_thresholds(self):
    # The low score cannot seed a track. After two high scores it may extend one.
    rows = np.array([[f, 0., 0., 10., 20., score] for f, score in ((0, .4), (1, .5), (2, .7), (3, .25), (5, .9), (208, .8))])
    with patch.object(kt, "cached", return_value=rows) as read:
      for method in kt.METHODS:
        frames = kt.track(Path("cache"), 16, "square", method)
        read.assert_called_with(Path("cache"), 16, "square")
        self.assertEqual(len(frames), 209)
        self.assertTrue(all(a.shape[1] == 6 and a.dtype == np.dtype(float) for a in frames))
        np.testing.assert_array_equal(frames[1], [[1., 0., 0., 10., 20., .5]])
        self.assertEqual(frames[0].shape, (0, 6))
        self.assertEqual(frames[4].shape, (0, 6))
        self.assertEqual(len(frames[3]), int(method != "greedy"))
        self.assertEqual(frames[5][0, 0], 2 if method == "greedy" else 1)
        self.assertGreater(frames[-1][0, 0], frames[5][0, 0])

  def test_reject_sparse_sequences_and_preserve_empty_timeline(self):
    with patch.object(kt, "cached", return_value=np.empty((0, 6))) as read:
      for key, source, method in ((13, "square", "bridge"), (17, "full", "greedy"), (16, "faster", "loose")):
        with self.assertRaises(ValueError):
          kt.track(Path("cache"), key, source, method)
      read.assert_not_called()
      frames = kt.track(Path("cache"), 17, "faster", "guarded")
      self.assertEqual([a.shape for a in frames], [(0, 6)] * 145)

  def test_future_detections_do_not_rewrite_past(self):
    rows = np.array([[0, 0, 0, 10, 20, .75], [0, 0, 0, 10, 20, .8], [1, 1, 1, 11, 21, .9]])
    for method in kt.METHODS:
      with patch.object(kt, "cached", side_effect=[rows, rows[:2]]):
        a, b = (kt.track(Path("cache"), 17, "faster", method) for _ in range(2))
      np.testing.assert_array_equal(a[0], b[0])
      np.testing.assert_array_equal(a[0][:, [0, 5]], [[1., .75], [2., .8]])


class TestKittiScoring(unittest.TestCase):
  def test_switch_gap_handoff_and_never_seen_are_distinct(self):
    people = [person(t, 0 if t < 5 else 1) for t in range(7)]
    people.append(person(7, 2))
    seen = [observations(*ids) for ids in [(1,), (), (1,), (2,), (), (2,), (3,), ()]]
    row = kt.score(Sequence(np.eye(3, 4), 8, np.array(people)), seen)
    self.assertEqual((row["hits"], row["misses"], row["unmatched"]), (5, 3, 0))
    self.assertEqual((row["targets"], row["tracks"], row["never_seen"], row["never_seen_1"]), (3, 3, 1, 1))
    self.assertEqual((row["fragmentations"], row["switches"], row["adjacent_switches"], row["handoffs"]), (1, 2, 2, 1))
    self.assertEqual((row["longest_miss"], row["longest_internal_gap"]), (1, 1))

  def test_gaps_exclude_ends_and_stable_runs_require_one_id(self):
    people = np.array([person(i, 3) for i in range(21)])
    frames = [observations()] * 2 + [observations(1)] * 5 + [observations()] * 5 + [observations(2)] * 4 + [observations(3)] * 5
    row = kt.score(Sequence(np.eye(3, 4), 21, people), frames)
    self.assertEqual((row["fragmentations_ge5"], row["longest_internal_gap"], row["stable_ge5"], row["stable_ge10"]), (1, 5, 1, 0))
    self.assertEqual((row["switches"], row["adjacent_switches"]), (2, 1))

  def test_never_matched_tracks_count_emissions_and_consecutive_runs(self):
    frames = [observations(1, 2, 3, 4), observations(2, 4)] + [observations(3, 4)] * 4 + [observations(4)] * 4
    row = kt.score(Sequence(np.eye(3, 4), 10, np.empty((0, 11))), frames)
    self.assertEqual(row["never_matched_tracks"], 4)
    self.assertEqual([row["never_matched_tracks_" + k] for k in ("1", "2to4", "5to9", "ge10")], [1] * 4)
    self.assertEqual((row["never_matched_tracks_frames"], row["unmatched"]), (18, 18))
    self.assertEqual((row["never_matched_run_ge5"], row["never_matched_max_run"]), (1, 10))

  def test_confidence_order_and_group_boundaries(self):
    gt = np.array([person(0, 0, 9.), person(1, 0, 10., 1, 1), person(2, 0, 20., 0, 2), person(3, 0, 40., 0, 3)])
    both = observations(1, 2)
    both[0, 5] = .25
    both[1, 3] = 5.  # Exactly half IoU. Higher confidence takes priority.
    seen = [both, observations(2), both[:1], observations()]
    row = kt.score(Sequence(np.eye(3, 4), 4, gt), seen)
    self.assertEqual((row["hits"], row["unmatched"], row["low_outputs"], row["low_hits"], row["switches"]), (3, 1, 2, 1, 1))
    for name in ("lt10", "10to20", "20to40", "ge40", "clear", "truncated", "unknown"):
      self.assertEqual(row[name + "_labels"], 1)
      self.assertEqual(row[name + "_hits"], int(name not in ("ge40", "unknown")))
    self.assertEqual((row["occluded_labels"], row["occluded_hits"]), (2, 2))

  def test_reject_duplicate_ids_and_incomplete_timelines(self):
    seq = Sequence(np.eye(3, 4), 3, np.array([person(0, 0), person(2, 0)]))
    for seen in ([observations()], [observations(1, 1)] * 3, [observations()] * 3, [observations(-1)] * 3):
      with self.assertRaises(ValueError):
        kt.score(seq, seen)
