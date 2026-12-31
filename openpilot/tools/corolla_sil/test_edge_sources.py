"""Independent counting checks for per-detector and per-person evidence."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import edge_sources as es
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestSources(unittest.TestCase):
  def test_categories_include_short_tracks_and_two_speed_boundaries(self):
    self.assertEqual([es.category(i) for i in (-2, -1, 0, 1, 17, 18, 32)],
                     ["short", "outside", "present", "soon", "soon", "later", "later"])
    self.assertEqual([es.bucket(v) for v in (0., .49, .5, 4.99, 5.)], ["below_half", "below_half", "below_five", "below_five", "moving"])
    for speed in (-1., np.inf, np.nan):
      with self.assertRaises(ValueError):
        es.bucket(speed)
    for t in (-3, 33):
      with self.assertRaises(ValueError):
        es.category(t)

  def test_joint_counts_include_misses_and_separate_duplicate_hits(self):
    a, b, c = (0, 7), (1, 7), (0, 8)
    first = {a: 2, b: 0, c: -2}
    states = [{a: 1}, {a: 2, b: 2}, {a: 2, b: 1}]
    self.assertEqual(es.overlap(first, [0., 6.], states), {
      ("below_half", "soon", 1, 6): 1, ("moving", "present", 4, 2): 1, ("below_half", "short", 0, 0): 1})
    for bad in (states[:2], [{b: 3}, {}, {}], [{(2, 7): 1}, {}, {}]):
      with self.assertRaises(ValueError):
        es.overlap(first, [0., 6.], bad)


class TestSourceEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.joint = read("edge_joint")
    cls.sources = read("edge_sources")

  def test_disjoint_states_and_exact_marginals(self):
    self.assertEqual(sum(int(r["labels"]) for r in self.joint), 9649)
    keys = set()
    for r in self.joint:
      key = tuple(r[k] for k in ("seq", "speed", "group", "prior_mask", "added_mask"))
      self.assertNotIn(key, keys)
      keys.add(key)
      self.assertIn(int(r["seq"]), es.KEYS)
      self.assertIn(r["speed"], es.BUCKETS)
      self.assertIn(r["group"], es.GROUPS)
      old, added = int(r["prior_mask"]), int(r["added_mask"])
      self.assertTrue(0 <= old < 8 and 0 <= added < 8 and not (old & added))
      self.assertGreater(int(r["labels"]), 0)
    combos = product(es.KEYS, es.SOURCES, es.BUCKETS, (*es.GROUPS, "unmatched"))
    for (seq, source, speed, group), r in zip(combos, self.sources, strict=True):
      self.assertEqual((int(r["seq"]), r["source"], r["speed"], r["group"]), (seq, source, speed, group))
      if group == "unmatched":
        continue
      bit = 1 << es.SOURCES.index(source)
      for k, mask in (("base", "prior_mask"), ("added", "added_mask")):
        count = sum(int(s["labels"]) for s in self.joint if int(s["seq"]) == seq and s["speed"] == speed
                    and s["group"] == group and int(s[mask]) & bit)
        self.assertEqual(int(r[k]), count)

  def test_speed_split_and_source_overlap(self):
    for speed, expected in zip(es.BUCKETS, ((1685, 1391, 9), (1258, 993, 15), (35, 17, 0)), strict=True):
      rows = [r for r in self.joint if r["speed"] == speed and r["group"] in ("present", "soon", "later")]
      self.assertEqual((sum(int(r["labels"]) for r in rows), sum(int(r["labels"]) for r in rows if int(r["prior_mask"])),
                        sum(int(r["labels"]) for r in rows if int(r["added_mask"]) and not int(r["prior_mask"]))), expected)
    for group, expected in zip((*es.GROUPS, "unmatched"), (8, 29, 71, 199, 72, 101), strict=True):
      self.assertEqual(sum(int(r["added"]) for r in self.sources if r["group"] == group), expected)

  def test_quasi_static_regionlets_agree_with_other_study(self):
    capture = {r["seq"]: r for r in read("edge_capture")}
    for key in ("16", "17"):
      rows = [r for r in self.sources if r["seq"] == key and r["source"] == "regionlets"]
      self.assertEqual(sum(int(r["added"])+int(r["base"]) for r in rows), int(capture[key]["warnings"]))
      self.assertEqual(sum(int(r["added"]) for r in rows), int(capture[key]["added"]))
      self.assertEqual(sum(int(r["added"]) for r in rows if r["speed"] != "below_half"), 0)
