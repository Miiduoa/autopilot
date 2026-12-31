"""Check the full matrix, paired successes and failures including body contacts after the line."""
from collections import Counter
from itertools import product
import unittest

from openpilot.tools.corolla_sil import crossing_side as side, crossing_side_score as score
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestSideEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_side")
    cls.rear = read("crossing_side_rear")
    cls.by_key = {(r["plant"], r["delay"], r["scene"], r["rule"]): r for r in cls.rows}

  def test_matrix(self):
    for rows, names in ((self.rows, side.NAMES), (self.rear, side.CLEAR)):
      expected = set(product(("nominal", "slow"), ("2", "5"), names, side.RULES))
      self.assertEqual(len(expected), len(rows))
      for r in rows:
        key = r["plant"], r["delay"], r["scene"], r["rule"]
        expected.remove(key)
        self.assertEqual(r["run"], self.by_key[key]["run"])
      self.assertFalse(expected)
    self.assertEqual(set(range(1, 101)), {int(r["run"]) for r in self.rows})

  def test_previous_camera_results(self):
    controls = score.references(ROOT)
    self.assertEqual(len(controls), 56)
    for (plant, delay, scene), old in controls.items():
      new = self.by_key[plant, str(delay), scene, "watch"]
      for k in old.keys() & new.keys() - {"diff_s", "scene", "run"}:
        self.assertEqual(new[k], old[k], (k, new))

  def test_first_contact(self):
    for r in self.rows:
      hit = bool(r["contact_s"])
      self.assertEqual(hit, bool(r["impact_kph"]))
      self.assertEqual(hit, r["min_m"] == "0.0")
      self.assertEqual(bool(r["tail_s"]), bool(r["passed_s"]))
      if r["tail_s"]:
        self.assertLessEqual(float(r["tail_s"]), float(r["passed_s"]))
        self.assertLessEqual(float(r["passed_s"])-float(r["tail_s"]), .01001)
      if hit:
        self.assertFalse(r["tail_s"])
        self.assertTrue(r["front_s"])
        self.assertFalse(r["terminal_stop"])
        for k in ("scan_s", "camera_s", "brake_s", "rearm_s", "front_s"):
          if r[k]:
            self.assertLessEqual(float(r[k]), float(r["contact_s"]))
        if r["contact_type"] == "side":
          self.assertLess(float(r["front_s"]), float(r["contact_s"]))
          self.assertTrue(0. < float(r["past_m"]) < 5.23)
        else:
          self.assertEqual(r["front_s"], r["contact_s"])

  def test_changes_from_watch(self):
    counts = [(17, 7, 0, 0), (8, 8, 14, 6), (13, 7, 4, 0), (4, 8, 18, 6), (2, 3, 19, 0)]
    for rule, (front, flank, gone, new) in zip(side.RULES, counts, strict=True):
      rows = [r for r in self.rows if r["rule"] == rule and r["scene"] not in side.CLEAR]
      self.assertEqual(len(rows), 52)
      self.assertEqual(Counter(r["contact_type"] for r in rows if r["contact_s"]), {"front": front, "side": flank})
      paired = Counter((bool(self.by_key[r["plant"], r["delay"], r["scene"], "watch"]["contact_s"]), bool(r["contact_s"])) for r in rows)
      self.assertEqual(paired[True, False], gone)
      self.assertEqual(paired[False, True], new)

  def test_added_information_and_new_hazard(self):
    for plant, delay in product(("nominal", "slow"), ("2", "5")):
      for name in ("down", "linger"):
        self.assertFalse(self.by_key[plant, delay, name, "buffer"]["release_s"])
      self.assertEqual(self.by_key[plant, delay, "down", "watch"]["contact_type"], "front")
      self.assertFalse(self.by_key[plant, delay, "down", "scan"]["contact_s"])
    x = self.by_key["nominal", "2", "turn100", "scan"]
    self.assertTrue(float(x["front_s"]) < float(x["scan_s"]) < float(x["contact_s"]))
    self.assertFalse(x["rearm_s"])
    self.assertLess(float(self.by_key["nominal", "2", "turn116", "watch"]["tail_s"]), 11.6)
    self.assertEqual(self.by_key["nominal", "2", "turn116", "wait"]["contact_s"], "12.4")

  def test_false_stops_and_follower_assumptions(self):
    for rule in side.RULES:
      group = [r for r in self.rows if r["scene"] in side.CLEAR and r["rule"] == rule]
      self.assertEqual(sum(bool(r["passed_s"]) for r in group), 12 if rule == "buffer" else 16)
      self.assertEqual(sum(bool(r["stop_s"]) for r in group if r["scene"] == "false"), 4)
    self.assertTrue(all(not r[k] for r in self.rear for k in ("same_hit_s", "approach_s", "watch_hit_s")))
    lowest = min(self.rear, key=lambda r: float(r["watch_gap_m"]))
    self.assertEqual((lowest["scene"], lowest["rule"], lowest["watch_gap_m"]), ("linger", "buffer", "0.0015"))
