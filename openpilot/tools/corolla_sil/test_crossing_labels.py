"""Offline label scoring and reconciliation with saved timing comparisons."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.crossing_labels import entry, groups, summarize, visibility
from openpilot.tools.corolla_sil.kitti_motion import Motion
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestCrossingLabels(unittest.TestCase):
  def setUp(self):
    self.track = np.zeros((4, 11))
    self.track[:, 0] = [4, 5, 6, 7]
    self.track[:, 1] = 9
    self.track[:, 2:6] = [2.5, 3., 14., 42.75]
    self.track[:, 6] = [-2., -1.6, -.8, 0.]
    self.track[:, 8] = [18., 16., 14., 12.]
    self.track[:, 9] = [0, 0, 1, 2]
    self.track[:, 10] = [3, 1, 2, 0]
    self.poses = np.tile(np.eye(4), (10, 1, 1))

  def crossing(self, track: np.ndarray) -> tuple[str, float, float]:
    side, t, z = entry(track, self.poses, 2)
    if t is None or z is None:
      self.fail("Expected a known crossing")
    return side, t, z

  def test_entry_is_relative_to_window_and_not_to_first_label(self):
    self.poses[:, 0, 3] = 12.  # common initial offset cancels
    side, t, z = self.crossing(self.track)
    self.assertEqual(side, "left")
    self.assertAlmostEqual(t, .35)
    self.assertAlmostEqual(z, 15.)
    self.poses[5, 0, 3] += .6
    self.assertAlmostEqual(self.crossing(self.track)[1], .28)

  def test_boundary_opposite_sides_and_censoring(self):
    pair = self.track[:2]
    self.assertEqual(entry(pair, self.poses, 2), ("unobserved", None, None))
    pair[:, 6] = [2., -2.]
    self.assertAlmostEqual(self.crossing(pair)[1], .22)
    pair[1, 6] = 1.2
    self.assertEqual(self.crossing(pair)[0], "right")
    self.assertAlmostEqual(self.crossing(pair)[1], .3)
    self.assertEqual(entry(pair[1:], self.poses, 2), ("already_inside", None, None))
    with self.assertRaises(ValueError):
      entry(self.track[[0, 2]], self.poses, 2)

  def test_unknown_is_not_visible_or_occluded(self):
    summary = visibility(self.track, 2)
    self.assertEqual([summary[f"occ{i}"] for i in range(4)], [1, 1, 1, 1])
    self.assertEqual([summary[f"trunc{i}"] for i in range(3)], [2, 1, 1])
    self.assertAlmostEqual(summary["first_obscured_s"], .3)
    self.assertEqual(summary["max_width_px"], 11.5)
    self.assertEqual(summary["min_height_px"], 39.75)
    self.assertAlmostEqual(summary["max_camera_xz_range_m"], np.hypot(18., 2.))
    self.track[1, 10] = 4
    with self.assertRaises(ValueError):
      visibility(self.track, 2)

  def test_delayed_reports_use_capture_prefix_once(self):
    k = (15, 2, 9)
    m = Motion(self.poses, self.poses, *(np.zeros(10) for _ in range(3)))
    row = {"run": "3", "seq": "15", "start": "2", "end": "9", "person": "9", "pose": "gps", "source": "square",
           "receipt_outcome": "0", "swept_outcome": "S", "method": "approach_plus_1",
           "label_s": ".2", "capture_s": ".2", "receipt_s": ".5", "swept_s": ".6"}
    rows = [row, {**row, "pose": "integrated"}, {**row, "run": "4", "receipt_outcome": "S"}]
    self.assertEqual(groups(rows), {k: rows[:2]})
    result = summarize(k, rows[:2], self.track, m)
    self.assertEqual((result["runs"], result["frames"], result["window_labels"]), (1, 2, 4))
    self.assertEqual((result["occ3"], result["occ2"]), (1, 0))
    self.assertAlmostEqual(result["max_swept_capture_s"], .3)
    self.assertAlmostEqual(result["integrated_entry_s"], .35)
    with self.assertRaises(ValueError):
      groups([row, row])
    for field, value in (("receipt_s", ".4"), ("label_s", ".1"), ("swept_s", ".61"), ("swept_s", ".9")):
      with self.subTest(field=field), self.assertRaises(ValueError):
        summarize(k, [{**row, field: value}], self.track, m)


class TestCrossingEvidence(unittest.TestCase):
  def test_window_denominators_and_entry_against_prior_contacts(self):
    cases = groups(read("receipt_probe"))
    rows = read("crossing_labels")
    self.assertEqual(len(rows), 4)
    self.assertEqual(len({(r["seq"], r["person"]) for r in rows}), 3)
    self.assertEqual(sum(int(r["runs"]) for r in rows), 19)
    expected = {(15, 30): (9, 3, 13, 0), (15, 40): (9, 3, 13, 0), (19, 580): (49, 0, 0, 0), (19, 900): (7, 3, 5, 0)}
    unique = set()
    for r in rows:
      seq, start, person = (int(r[name]) for name in ("seq", "start", "person"))
      peers = cases.pop((seq, start, person))
      self.assertEqual(int(r["runs"]), len({p["run"] for p in peers}))
      frames = int(r["frames"])
      occ = tuple(int(r[f"occ{i}"]) for i in range(4))
      self.assertEqual(occ, expected[seq, start])
      self.assertEqual(sum(occ), frames)
      self.assertEqual(int(r["trunc0"]), frames)
      self.assertEqual(int(r["trunc1"]) + int(r["trunc2"]), 0)
      self.assertEqual(int(r["window_occ3"]), 14 if person == 56 else 0)
      first = round(float(r["label_s"]) * 10)
      last = max(round((float(p["swept_s"]) - float(p["receipt_s"]) + float(p["capture_s"])) * 10) for p in peers)
      self.assertEqual(last - first + 1, frames)
      unique.update((seq, person, start + t) for t in range(first, last + 1))
      for pose in ("gps", "integrated"):
        selected = [p for p in peers if p["pose"] == pose]
        self.assertEqual(int(r[f"{pose}_rows"]), len(selected))
        self.assertEqual({(p["kind"], p["contact_s"]) for p in selected}, {("side", r[f"{pose}_entry_s"])})
    self.assertFalse(cases)
    self.assertEqual(len(unique), 89)
    for pose in ("gps", "integrated"):
      self.assertEqual(sum(int(r[f"{pose}_rows"]) for r in rows), 16)
