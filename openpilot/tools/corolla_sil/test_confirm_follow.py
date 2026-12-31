"""Regression tests for the two-frame follow-up, clock alignment, and delayed rear cost accounting."""
from collections import Counter
from itertools import product
import unittest

import numpy as np

from openpilot.tools.corolla_sil import confirm_follow as study, confirm_follow_rear as rear
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestRear(unittest.TestCase):
  def test_batch_matches_scalar(self):
    settings = [("normal", lag, cap, gap, target) for lag, cap, gap, target in product((.5, 2.), (1., 2.5), (3., 9.), (0., .5, 1.5))]
    lead = np.r_[np.full(201, 5.), np.linspace(5., 0., 351), np.zeros(300), np.linspace(0., 1., 150), np.ones(300), np.zeros(400)]
    speed, gaps = rear.curves(lead, settings)
    for i, (_, lag, cap, gap, target) in enumerate(settings):
      if target == .5:
        expected = rear.old.spacing(lead, lag, cap, gap, target)
      else:
        expected = rear.old.driver.follow(lead, "spacing" if target else "speed", lag, cap, gap)
      np.testing.assert_allclose(speed[i], expected, atol=1e-10, rtol=0.)
      actual = gap+rear.old.driver.distance(lead)-rear.old.driver.distance(expected)
      np.testing.assert_allclose(gaps[i], actual, atol=1e-10, rtol=0.)
    shorter, _ = rear.curves(lead[:799], settings)
    np.testing.assert_array_equal(shorter, speed[:, :799])

  def test_invalid_settings(self):
    for lag, cap, initial, target in ((0., 1., 3., 1.5), (.015, 1., 3., 1.5), (.5, 0., 3., 1.5), (.5, 1., 1.5, 1.5)):
      with self.assertRaises(ValueError):
        rear.curves(np.ones(100), [("test", lag, cap, initial, target)])

  def test_final_fraction(self):
    v = np.array([1., .01, 0., 0., 2., 1.])
    partial = rear.cost(v, 1, .015)
    self.assertAlmostEqual(partial["loss"], .005)
    self.assertAlmostEqual(partial["brake_s"], .005)
    self.assertAlmostEqual(partial["peak"], 1.)
    self.assertEqual(partial["stops"], 0)
    complete = rear.cost(v, 1, .05)
    self.assertEqual(complete["stops"], 1)
    self.assertAlmostEqual(complete["stop_s"], .02)
    self.assertAlmostEqual(complete["loss"], 1.01)
    self.assertAlmostEqual(complete["brake_s"], .02)
    with self.assertRaises(ValueError):
      rear.cost(v, 1, .06)

  def test_precontact_and_censored_metrics(self):
    setting = ("test", .5, 2.5, .1, 0.)
    lead = np.ones(3501)
    stop = lead.copy()
    stop[101:] = 0.
    histories = rear.old.histories({"roll": stop, "close": stop}, "speed", .5, 2.5, .1)
    early = rear.score(histories, 2., setting)
    self.assertEqual(early["event"], "early")
    self.assertAlmostEqual(early["pre_s"], 1.105)
    for field in ("cut_s", "rear_mps", "change_m", "margin_peak", "confirm_loss"):
      self.assertIsNone(early[field])
    histories = rear.old.histories({"roll": lead, "close": stop}, "speed", .5, 2.5, .1)
    row = rear.score(histories, 1., setting)
    self.assertEqual(row["event"], "confirm")
    self.assertAlmostEqual(row["confirm_hit_s"], 1.105)
    self.assertEqual(row["cut_s"], row["confirm_hit_s"])
    self.assertEqual(row["confirm_loss"], 0.)
    self.assertAlmostEqual(row["margin_end_m"], .1)
    summary = study.summary([early, row])
    self.assertEqual([summary[k] for k in ("early", "confirm_only", "clear")], [1, 1, 0])
    self.assertIsNone(summary["loss_mean"])


class TestEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.front = read("confirm_follow")
    cls.grid = read("confirm_follow_grid")
    cls.examples = read("confirm_follow_examples")
    cls.trace = read("confirm_follow_trace")
    cls.refs = study.references(ROOT)

  def test_front_pairs(self):
    self.assertEqual(len(self.front), 24)
    seen = set()
    for row in self.front:
      key = (row["plant"], int(row["delay"])), int(row["cm"]), row["phase"]
      self.assertNotIn(key, seen)
      seen.add(key)
      base, changed = (self.refs[*key, name] for name in rear.NAMES)
      self.assertFalse(base["stop2_s"] or base["contact_s"] or changed["contact_s"])
      for col in ("receipt_s", "stop2_s", "go2_s"):
        self.assertEqual(row[col], changed[col])
      self.assertEqual(row["change_s"], changed["changed_s"])
      self.assertEqual(row["change_s"], changed["proof_s"])
      self.assertAlmostEqual(float(row["change_s"])-float(row["receipt_s"]), .1)
      self.assertAlmostEqual(float(row["pause_s"]), float(row["go2_s"])-float(row["stop2_s"]))
      self.assertGreater(float(row["extra_s"]), 0.)
      for name, original in zip(rear.NAMES, (base, changed), strict=True):
        self.assertEqual(row[name+"_peak"], original["decel"])
        self.assertEqual(row[name+"_tail_s"], original["tail_s"])
    self.assertEqual(seen, set(product(study.prior.study.PAIRS, study.prior.study.CM, ("fixed", "aligned"))))

  def test_grid_sizes_and_events(self):
    self.assertEqual(len(self.grid), 120)
    seen = set()
    for row in self.grid:
      key = tuple(row[k] for k in ("plant", "delay", "cm", "phase", "group", "target_m"))
      self.assertNotIn(key, seen)
      seen.add(key)
      group, target = key[-2], float(key[-1])
      n = sum(s[0] == group and s[-1] == target for s in rear.designs(int(row["cm"])))
      self.assertGreater(n, 0)
      self.assertEqual(sum(int(row[k]) for k in ("early", "clear", "both", "margin_only", "confirm_only")), n)
      self.assertLessEqual(int(row["peak_up"])+int(row["peak_down"]), int(row["clear"]))
      self.assertLessEqual(int(row["new_stop"]), int(row["clear"]))
      if target:
        self.assertLessEqual(int(row["all_clear"]), int(row["clear"]))
        self.assertLessEqual(int(row["feedback_peak_down"])+int(row["feedback_peak_up"]), int(row["all_clear"]))
      else:
        self.assertFalse(row["all_clear"])
    for group, target, expected in (
      ("standard", "0.0", [864, 2208, 0, 0, 2208]), ("standard", "1.5", [840, 2232, 0, 0, 1337]),
      ("gentle", "0.0", [576, 176, 2, 14, 176]), ("gentle", "1.5", [564, 204, 0, 0, 70]),
      ("late", "0.0", [152, 136, 0, 0, 136]), ("late", "1.5", [108, 176, 0, 4, 50]), ("late", "0.5", [108, 171, 5, 4, 39]),
    ):
      subset = [r for r in self.grid if (r["group"], r["target_m"]) == (group, target)]
      self.assertEqual([sum(int(r[k]) for r in subset) for k in ("early", "clear", "both", "confirm_only", "new_stop")], expected)
    ordinary = [r for r in self.grid if (r["group"], r["target_m"]) == ("standard", "1.5")]
    self.assertEqual([sum(int(r[k]) for r in ordinary) for k in ("peak_up", "peak_down", "all_clear", "feedback_peak_up")],
                     [1727, 67, 2208, 646])

  def test_contact_cutoffs(self):
    events = Counter()
    for row in self.examples:
      if row["event"] == "early":
        self.assertTrue(row["pre_kph"])
        self.assertFalse(row["cut_s"] or row["change_m"] or row["confirm_peak"])
        continue
      self.assertGreater(float(row["pre_min_m"]), 0.)
      times = [float(row[k+"_hit_s"]) for k in rear.NAMES if row[k+"_hit_s"]]
      self.assertEqual(float(row["cut_s"]), min(times, default=35.))
      for name in rear.NAMES:
        self.assertLessEqual(float(row[name+"_peak"]), float(row["cap"])+1e-8)
        if row[name+"_hit_s"] == row["cut_s"]:
          self.assertEqual(float(row[name+"_end_m"]), 0.)
      if times:
        events[row["event"]] += 1
    self.assertEqual(events, {"confirm": 22, "margin+confirm": 7})

  def test_delayed_feedback(self):
    for delay, lag, target, gap, end, kph in (("2", "2.5", "0.5", "13.5", "25.48124", "0.82813"),
                                              ("5", "3.0", "1.5", "18.0", "22.5979", "4.0827")):
      records = [r for r in self.trace if r["delay"] == delay]
      self.assertEqual(records[0]["t"], "0.0")
      self.assertEqual(records[0]["confirm_gap"], gap)
      self.assertEqual(records[-1]["t"], end)
      self.assertEqual(float(records[-1]["confirm_gap"]), 0.)
      self.assertGreater(float(records[-1]["margin_gap"]), 0.)
      self.assertAlmostEqual(3.6*(float(records[-1]["confirm_rear"])-float(records[-1]["confirm_front"])), float(kph), delta=5e-5)
      change, = [float(r["change_s"]) for r in self.front if r["plant"] == "slow" and r["delay"] == delay and
                 r["cm"] == "900" and r["phase"] == "fixed"]
      for r in records:
        self.assertEqual((r["lag_s"], r["target_m"]), (lag, target))
        if float(r["t"]) <= change+float(lag):
          self.assertEqual(r["margin_rear"], r["confirm_rear"])
        if float(r["t"]) <= change:
          self.assertEqual(r["margin_gap"], r["confirm_gap"])


if __name__ == "__main__":
  unittest.main()
