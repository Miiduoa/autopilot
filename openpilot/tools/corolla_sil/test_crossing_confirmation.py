"""Consecutive confirmation tests and paired, exploratory Regionlets evidence."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_confirmation as cc
from openpilot.tools.corolla_sil import crossing_forecast as cf
from openpilot.tools.corolla_sil import crossing_other
from openpilot.tools.corolla_sil.test_crossing_other import scene
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestConfirmation(unittest.TestCase):
  def test_adjacent_same_id_only_and_ordinary_preserved(self):
    _, motion = scene(8, [])
    pairs = [(0, 1), (1, 2), (2, 2), (2, 1), (3, 1), (4, 1), (6, 1), (7, 3)]
    captures = np.array([[t, uid, 3., 1.7, 10.] for t, uid in pairs])
    pred = cf.forecast(captures, motion)
    ordinary = np.array([False] * 7 + [True])
    proposed = np.array([True, True, True, True, False, True, True, True])
    pred = replace(pred, original=ordinary.copy(), proposed=proposed.copy())
    np.testing.assert_array_equal(cf.confirmed(captures, pred), [False, False, True, False, False, False, False, True])
    np.testing.assert_array_equal(pred.original, ordinary)
    np.testing.assert_array_equal(pred.proposed, proposed)

  def test_prior_proposal_precedes_depth_filter(self):
    seq, motion = scene(5, [])
    # Moving toward the band. At capture 2 the raw extension predicts
    # crossing, but that box is beyond 35 m and has no prior support.
    captures = np.array([[t, 1., 3.6 - .1 * t, 1.7, z] for t, z in enumerate([36., 36., 36., 35., 34.])])
    plans = cc.masks(captures, motion)
    np.testing.assert_array_equal(plans["original"], np.zeros(5, dtype=bool))
    np.testing.assert_array_equal(plans["proposed"], [False, False, True, True, True])
    np.testing.assert_array_equal(plans["confirmed"], [False, False, False, True, True])
    empty = np.empty(0, dtype=int)
    counts = crossing_other.score(seq, captures, np.full(5, -1), empty, empty, plans["confirmed"], plans["original"])
    self.assertEqual((counts["exclusive"], counts["unmatched_warn"]), (2, 2))
    pred = cf.forecast(captures, motion, start=3)
    np.testing.assert_array_equal(cf.confirmed(captures, pred), [False, False, False, False, True])

  def test_changing_axes_and_future_independence(self):
    _, motion = scene(6, [])
    # World X=3.6-.1*t. At t=2 a different camera heading puts that
    # capture outside even the extended lateral projection.
    captures = np.array([[t, 1., 3.6 - .1 * t, 1.7, 10.] for t in range(6)])
    c, s = np.cos(-.2), np.sin(-.2)
    motion.integrated[2, :3, :3] = [[c, 0., s], [0., 1., 0.], [-s, 0., c]]
    captures[2, 2:] = motion.integrated[2, :3, :3].T @ captures[2, 2:]
    result = cc.masks(captures, motion)
    np.testing.assert_array_equal(result["proposed"][:5], [False, False, False, True, True])
    self.assertFalse(result["confirmed"][3])
    self.assertTrue(result["confirmed"][4])
    motion.integrated[5, 0, 3] = 50.
    captures[5, 2] = 0.
    changed = cc.masks(captures, motion)
    for name, initial in result.items():
      np.testing.assert_array_equal(initial[:5], changed[name][:5])
    self.assertTrue(changed["original"][5] and changed["confirmed"][5])

  def test_empty_and_excluded_sequences(self):
    seq, motion = scene(3, [])
    empty = np.empty((0, 6))
    for row in cc.evaluate(3, seq, motion, empty):
      self.assertEqual((row["captures"], row["warnings"], row["frames"]), (0, 0, 3))
    for key in (15, 19):
      with self.assertRaises(ValueError):
        cc.evaluate(key, seq, motion, empty)


class TestConfirmationEvidence(unittest.TestCase):
  def test_same_inputs_supersets_and_paired_counts(self):
    rows = read("crossing_confirmation")
    self.assertEqual([r for r in rows if r["method"] != "confirmed"], read("crossing_other"))
    self.assertEqual(len(rows), 57)
    numeric = [Counter({k: int(v) for k, v in row.items() if k not in ("seq", "method")}) for row in rows]
    for index, (old, more, kept) in enumerate(zip(numeric[::3], numeric[1::3], numeric[2::3], strict=True)):
      self.assertEqual([r["method"] for r in rows[3 * index:3 * index + 3]], ["original", "proposed", "confirmed"])
      self.assertEqual({int(r["seq"]) for r in rows[3 * index:3 * index + 3]}, {crossing_other.KEYS[index]})
      for k in ("raw", "frames", "labels", "people", "captures", "positive", "negative", "unknown", "future_only",
                "later_only", "matched", "matched_positive", "events", "positive_frames"):
        self.assertEqual((kept[k], more[k]), (old[k], old[k]))
      for k in ("lateral", "warnings", "hits", "future_hits", "negative_warn", "unknown_warn", "unmatched_warn", "later_hits",
                "extended_negative_warn", "extended_unknown_warn", "warning_frames", "correct_frames", "extra_frames", "hit_events"):
        self.assertTrue(old[k] <= kept[k] <= more[k])
      for k, delta in (("warnings", "exclusive"), ("hits", "exclusive_hits"), ("negative_warn", "exclusive_negative"),
                       ("unknown_warn", "exclusive_unknown"), ("unmatched_warn", "exclusive_unmatched"),
                       ("warning_frames", "exclusive_frames"), ("extra_frames", "exclusive_extra_frames")):
        self.assertEqual(kept[k] - old[k], kept[delta])
      self.assertEqual(kept["hits"] + kept["misses"], kept["positive"])
      self.assertEqual(kept["warnings"], kept["hits"] + kept["negative_warn"] + kept["unknown_warn"] + kept["unmatched_warn"])
      self.assertEqual(kept["warnings"], kept["hits"] + kept["later_hits"] + kept["extended_negative_warn"]
                       + kept["extended_unknown_warn"] + kept["unmatched_warn"])
      self.assertEqual(kept["warning_frames"], kept["correct_frames"] + kept["wrong_only_frames"] + kept["extra_frames"])
    counts = sum(numeric[2::3], Counter())
    self.assertEqual((counts["warnings"], counts["hits"], counts["misses"], counts["future_hits"]), (1232, 691, 161, 186))
    self.assertEqual((counts["exclusive_hits"], counts["exclusive_negative"], counts["exclusive_unknown"], counts["exclusive_unmatched"]),
                     (13, 76, 16, 25))
    self.assertEqual((counts["later_hits"], counts["extended_negative_warn"], counts["extended_unknown_warn"]), (57, 91, 90))
    self.assertEqual((counts["warning_frames"], counts["extra_frames"], counts["warning_runs"], counts["fragmentations"]), (506, 238, 92, 37))
    active = {k: r["exclusive_hits"] for k, r in zip(crossing_other.KEYS, numeric[2::3], strict=True) if r["exclusive_hits"]}
    self.assertEqual(active, {16: 10, 17: 3})
