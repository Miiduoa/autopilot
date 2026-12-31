"""Audit the extra desktop-only response against paired approach trajectories."""
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_passage_close as trial, crossing_passage_margin as margin
from openpilot.tools.corolla_sil.test_crossing_passage_evidence import CM, GROUPS, fields, key
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestCombined(unittest.TestCase):
  def test_only_selected_near_position(self):
    for location, v in product((None, 18., 20., 21.), (.4, .5, .51, .8)):
      item = margin.Entry(location, location is None, location is None)
      x = 17.5 if location == 18. else 19.5
      if location == 21.:
        x = 20.
      before, stop = margin.action(item, x, v, 0.)
      expected = -3. if v > .5 and location == 20. else before
      self.assertEqual(trial.combined(item, x, v, 0.), (expected, stop))

  def test_first_change(self):
    class Fake:
      cols = {"x": np.ones(11)*20., "aEgo": np.zeros(11), "vEgo": np.ones(11)*.7}
    a = margin.Entry(None, True, True)
    b = margin.Entry(20.4, False, False)
    self.assertIsNone(trial.first_change((Fake(), (a, a, a))))
    self.assertEqual(trial.first_change((Fake(), (a, a, b))), .1)
    with self.assertRaises(ValueError):
      trial.check_change((Fake(), (a, a, b)), (Fake(), (a, b, b)))

  def test_complete_design(self):
    rows = read("crossing_passage_close")
    self.assertEqual(len(rows), 216)
    cases = {key(r): r for r in rows}
    self.assertEqual(len(cases), len(rows))
    prior = {key(r): r for r in read("crossing_passage_margin")}
    expected = set(product(GROUPS, CM, ("fixed", "aligned", "later"), ("walk", "run", "one"), ("margin", "combined")))
    for k, r in cases.items():
      plant, delay, cm, tag, start, kind, mode = k
      expected.remove(((plant, delay), cm, tag, kind, mode))
      ref = prior[plant, delay, cm, tag, start, "walk" if kind == "one" else kind, "margin"]
      self.assertEqual(ref["receipt_room_m"], r["receipt_room_m"])
      self.assertAlmostEqual(start+.1+int(delay)/10., float(r["receipt_s"]))
      if kind == "one":
        self.assertFalse(r["entry_s"] or r["contact_s"])
      if mode == "margin":
        self.assertFalse(r["changed_s"])
        if kind != "one" or tag == "fixed":
          ref = prior[plant, delay, cm, "one" if kind == "one" else tag, start, kind, mode]
          names = sorted(r.keys() & ref.keys()-{"group", "run"})
          self.assertEqual(fields(r, names), fields(ref, names))
      else:
        original = cases[(*k[:-1], "margin")]
        if r["changed_s"]:
          self.assertTrue(float(r["receipt_s"]) <= float(r["use_s"]) <= float(r["changed_s"]) <= float(r["contact_s"] or 35.))
        else:
          names = sorted(r.keys()-{"run", "mode"})
          self.assertEqual(fields(r, names), fields(original, names))
    self.assertFalse(expected)

  def test_first_contact(self):
    for r in read("crossing_passage_close"):
      entered = bool(r["entry_s"])
      hit = entered and bool(r["front_s"]) and (not r["tail_s"] or float(r["tail_s"]) >= float(r["entry_s"]))
      self.assertEqual(hit, bool(r["contact_s"]))
      self.assertEqual(hit, float(r["gap_m"]) == 0.)
      if hit:
        self.assertEqual(float(r["contact_s"]), max(float(r["front_s"]), float(r["entry_s"])))
        self.assertEqual(r["end_kph"], r["impact_kph"])
      if r["go2_s"]:
        self.assertLess(float(r["stop2_s"]), float(r["go2_s"]))

  def test_avoidance_and_regression(self):
    rows = read("crossing_passage_close")
    pairs = {key(r): r for r in rows}
    for tag, hits, avoided, false_stops, stalled in (("fixed", 0, 12, 12, 12), ("aligned", 10, 14, 12, 7), ("later", 24, 0, 0, 0)):
      subset = [r for r in rows if r["mode"] == "combined" and r["group"] == tag]
      crossing = [r for r in subset if r["kind"] != "one"]
      sidewalk = [r for r in subset if r["kind"] == "one"]
      self.assertEqual(sum(bool(r["contact_s"]) for r in crossing), hits)
      self.assertEqual(sum(bool(r["stop2_s"]) for r in sidewalk), false_stops)
      self.assertEqual(sum(r["result"] == "S" for r in sidewalk), stalled)
      saved = 0
      for r in crossing:
        before = pairs[(*key(r)[:-1], "margin")]
        if r["contact_s"]:
          self.assertTrue(before["contact_s"])
          self.assertLessEqual(float(r["impact_kph"]), float(before["impact_kph"]))
        elif before["contact_s"]:
          saved += 1
          self.assertEqual(r["result"], "S")
      self.assertEqual(saved, avoided)

  def test_same_vehicle_response_different_people(self):
    records = {key(r): r for r in read("crossing_passage_close")}
    for plant, delay in GROUPS:
      for cm in CM:
        rows = [r for k, r in records.items() if k[:4] == (plant, delay, cm, "fixed") and k[-1] == "combined"]
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({fields(r, ("run", "stop2_s", "end_m")) for r in rows}), 1)
        self.assertTrue(all(r["result"] == "S" for r in rows))

  def test_late_counterexample(self):
    case = ("nominal", "2", "540", "later", 22., "walk")
    records = {key(r): r for r in read("crossing_passage_close")}
    roll = {key(r): r for r in read("crossing_passage_margin")}[(*case, "roll")]
    self.assertLess(float(roll["tail_s"]), float(roll["entry_s"]))
    for method in trial.MODES:
      r = records[(*case, method)]
      self.assertEqual(r["result"], "L")
      self.assertGreater(float(r["impact_kph"]), 10.)
      self.assertLess(float(r["receipt_room_m"]), .025)
