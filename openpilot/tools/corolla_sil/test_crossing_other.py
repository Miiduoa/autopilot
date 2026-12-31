"""Synthetic axis, label censoring, attribution and 19-clip audit tests."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_other as other
from openpilot.tools.corolla_sil.crossing_forecast import forecast
from openpilot.tools.corolla_sil.kitti_labels import Sequence
from openpilot.tools.corolla_sil.kitti_motion import Motion
from openpilot.tools.corolla_sil.moving_gate import swept_observations
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read

P2 = np.array([[100., 0., 20., 0.], [0., 100., 10., 0.], [0., 0., 1., 0.]])


def person(t, pid, x, z=10.):
  return [t, pid, 15., 10., 25., 27., x, 1.7, z, 0., 0.]


def scene(n, rows):
  poses = np.repeat(np.eye(4)[None], n, axis=0)
  seq = Sequence(P2, n, np.array(sorted(rows), float).reshape(-1, 11))
  return seq, Motion(poses, poses, np.zeros(n), np.zeros(n), np.zeros(n))


class TestOther(unittest.TestCase):
  def test_exact_horizons_gaps_and_closed_band(self):
    rows = [person(t, 0, 1.2 if t == 17 else 1.201, 35.) for t in range(18)]
    rows += [person(t, 1, -1.2 if t == 32 else -2.) for t in range(33)]
    rows += [person(t, 2, 0. if t == 17 else 3.) for t in range(18) if t != 4]
    rows += [person(t, 3, 0., 35.001) for t in range(33)]
    seq, motion = scene(33, rows)
    early, later = other.first_inside(seq, motion), other.first_inside(seq, motion, 32)
    np.testing.assert_array_equal(early[:4], [17, other.CLEAR, other.UNKNOWN, other.CLEAR])
    np.testing.assert_array_equal(later[:4], [17, 32, other.UNKNOWN, other.CLEAR])
    np.testing.assert_array_equal(early[-2:], [0, other.UNKNOWN])
    np.testing.assert_array_equal(later[-2:], [0, other.UNKNOWN])

  def test_future_centers_use_capture_axis(self):
    rows = [person(0, 0, 3.), person(0, 1, -3.), person(1, 0, 0.), person(1, 1, -3.)]
    seq, motion = scene(2, rows)
    motion.integrated[1, 0, 3] = 3.
    # A later centerline observation can miss this earlier fixed corridor,
    # while an off-center one enters it.
    np.testing.assert_array_equal(other.first_inside(seq, motion), [other.UNKNOWN, 1, 0, other.UNKNOWN])
    motion.integrated[1, 0, 3] = 0.
    motion.integrated[1, :3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
    seq.people[2:, 8] = .5
    # Future Z=.5 becomes X=.5 here. Person zero has transformed Z=0.
    np.testing.assert_array_equal(other.first_inside(seq, motion), [other.UNKNOWN, 1, 0, other.UNKNOWN])

  def test_warm_capture_history_no_future_pose_or_detection(self):
    _, motion = scene(8, [])
    captures = np.array([[i, 1, 3.6 - .1 * i, 1.7, 12.] for i in range(8)])
    plan = forecast(captures, motion)
    np.testing.assert_array_equal(plan.original, other.original(captures, motion))
    self.assertFalse(plan.original[2])
    self.assertTrue(plan.proposed[2])
    self.assertFalse(plan.proposed[:2].any())
    # At a window's first receipt the original delayed gate should agree
    # with the local capture-axis test, retaining pre-window history.
    for i in range(6):
      frame, idx, _ = swept_observations(captures, motion, i, 7)
      self.assertEqual(bool(plan.original[i]), bool(((frame == 2) & (idx == i)).any()))
    captures[3:, 2] = -1.
    motion.integrated[3:, 0, 3] = 50.
    changed = forecast(captures, motion)
    for key in ("original", "proposed"):
      np.testing.assert_array_equal(getattr(changed, key)[:3], getattr(plan, key)[:3])

  def test_current_identity_depth_and_unmatched(self):
    seq, motion = scene(2, [person(0, 4, 0.), person(0, 5, 3.), person(1, 4, .3)])
    labels = other.first_inside(seq, motion)
    obs = np.array([[0, 1, 0., 1.7, 35.001], [0, 2, 0., 1.7, 35.], [0, 3, 0., 1.7, 20.], [1, 1, .3, 1.7, 10.]])
    chosen = np.ones(4, dtype=bool)
    counts = other.score(seq, obs, np.array([4, 5, -1, 4]), labels, labels, chosen, ~chosen)
    self.assertEqual((counts["warnings"], counts["hits"], counts["unknown_warn"], counts["unmatched_warn"]), (3, 1, 1, 1))
    self.assertEqual((counts["wrong_only_frames"], counts["correct_frames"], counts["extra_frames"]), (1, 1, 0))
    with self.assertRaises(ValueError):
      other.score(seq, obs, np.array([4, 5, 5, 4]), labels, labels, chosen, ~chosen)

  def test_positive_events_are_per_person_and_break_on_gaps(self):
    seq, _ = scene(7, [person(t, pid, 0.) for t in (0, 1, 2, 4, 5, 6) for pid in (1, 2)])
    positive = np.ones(len(seq.people), dtype=bool)
    hit = (seq.people[:, 1] == 1.) & np.isin(seq.people[:, 0], [0, 2, 4, 6])
    self.assertEqual(other.episodes(seq.people, positive, hit), {"events": 4, "hit_events": 2, "fragmentations": 2})

  def test_empty_annotations_and_threshold(self):
    seq, motion = scene(4, [])
    obs = np.array([[0, 15., 10., 25., 27., .999], [2, 15., 10., 25., 27., 1.]])
    for row in other.evaluate(3, seq, motion, obs):
      self.assertEqual((row["captures"], row["unmatched_warn"], row["extra_unlabeled_frames"]), (1, 1, 1))
    for row in other.evaluate(3, seq, motion, np.empty((0, 6))):
      self.assertEqual((row["labels"], row["warnings"], row["frames"]), (0, 0, 4))
    for key in (15, 19):
      with self.assertRaises(ValueError):
        other.evaluate(key, seq, motion, obs)


class TestOtherEvidence(unittest.TestCase):
  def test_gain_concentrated_in_two_near_stationary_recordings(self):
    motion = {int(r["seq"]): r for r in read("motion")}
    rest = Counter()
    for row in read("crossing_other"):
      if row["method"] != "proposed":
        continue
      key = int(row["seq"])
      if key in (16, 17):
        self.assertEqual(motion[key]["speed_lt_0p1_frames"], row["frames"])
        self.assertLess(float(motion[key]["speed_max_mps"]), .1)
      else:
        rest.update({k: int(row[k]) for k in ("positive", "exclusive_hits", "exclusive", "exclusive_extra_frames")})
    self.assertEqual((rest["positive"], rest["exclusive_hits"], rest["exclusive"], rest["exclusive_extra_frames"]), (21, 0, 99, 69))

  def test_denominators_and_change_by_sequence(self):
    rows = read("crossing_other")
    keys = tuple(i for i in range(21) if i not in (15, 19))
    self.assertEqual([(int(r["seq"]), r["method"]) for r in rows], [(k, m) for k in keys for m in ("original", "proposed")])
    counts = [Counter({k: int(v) for k, v in r.items() if k not in ("seq", "method")}) for r in rows]
    for r in counts:
      self.assertGreaterEqual(min(r.values()), 0)
      self.assertEqual(r["labels"], r["positive"] + r["negative"] + r["unknown"])
      self.assertEqual(r["positive"], r["hits"] + r["misses"])
      self.assertLessEqual(r["hits"], r["matched_positive"])
      self.assertLessEqual(r["matched_positive"], r["positive"])
      self.assertLessEqual(r["future_hits"], r["future_only"])
      self.assertLessEqual(r["later_hits"], r["later_only"])
      self.assertLessEqual(r["warnings"], r["lateral"])
      self.assertEqual(r["warnings"], r["hits"] + r["negative_warn"] + r["unknown_warn"] + r["unmatched_warn"])
      self.assertEqual(r["warnings"], r["hits"] + r["later_hits"] + r["extended_negative_warn"] + r["extended_unknown_warn"] + r["unmatched_warn"])
      self.assertEqual(r["warning_frames"], r["correct_frames"] + r["wrong_only_frames"] + r["extra_frames"])
      self.assertLessEqual(r["extra_unknown_frames"] + r["extra_unlabeled_frames"], r["extra_frames"])
    old, new = counts[::2], counts[1::2]
    for a, b in zip(old, new, strict=True):
      for name in ("frames", "labels", "positive", "negative", "unknown", "events", "matched", "captures", "future_only", "later_only"):
        self.assertEqual(a[name], b[name])
      for field, exclusive in (("warnings", "exclusive"), ("hits", "exclusive_hits"), ("negative_warn", "exclusive_negative"),
                               ("unknown_warn", "exclusive_unknown"), ("unmatched_warn", "exclusive_unmatched"),
                               ("warning_frames", "exclusive_frames"), ("extra_frames", "exclusive_extra_frames")):
        self.assertEqual(a[exclusive], 0)
        self.assertEqual(b[field] - a[field], b[exclusive])
    a, b = sum(old, Counter()), sum(new, Counter())
    self.assertEqual((a["frames"], a["labels"], a["people"], a["raw"], a["captures"]), (6573, 4630, 94, 334106, 6090))
    self.assertEqual((a["positive"], a["future_only"], a["negative"], a["unknown"]), (852, 274, 2372, 1406))
    self.assertEqual((a["hits"], b["hits"], a["future_hits"], b["future_hits"]), (678, 692, 173, 187))
    self.assertEqual((b["exclusive"], b["exclusive_negative"], b["exclusive_unknown"], b["exclusive_unmatched"]), (261, 130, 53, 64))
    self.assertEqual((b["later_hits"] - a["later_hits"], b["extended_negative_warn"] - a["extended_negative_warn"]), (30, 80))
    self.assertEqual((a["fragmentations"], b["fragmentations"], a["extra_frames"], b["extra_frames"]), (41, 37, 203, 291))
    self.assertEqual({k: r["exclusive_hits"] for k, r in zip(keys, new, strict=True) if r["exclusive_hits"]}, {16: 10, 17: 4})
