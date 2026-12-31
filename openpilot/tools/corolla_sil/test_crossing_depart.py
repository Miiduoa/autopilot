"""Release-clock, coverage, fixed-reference and clearance checks for the desktop launch study."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_depart as depart, crossing_depart_study as study, crossing_rays as rays
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestDeparture(unittest.TestCase):
  def test_design(self):
    grid = list(depart.grid())
    self.assertEqual((len(grid), len(set(grid))), (40, 40))
    self.assertEqual(sum(c.setting.rule == "wait" for c in grid), 8)
    for key, value in (("vehicle", "unknown"), ("delay", 0), ("profile", "unknown")):
      with self.assertRaises(ValueError):
        replace(grid[0], **{key: value})

  def test_settings(self):
    for c in depart.grid():
      before = depart.replay.PLANTS[c.vehicle]
      after = c.setting.parameters(c.vehicle)
      self.assertAlmostEqual(after.gain, before.gain*c.setting.scale)
      self.assertAlmostEqual(after.gas_tau-before.gas_tau, c.setting.lag)
      self.assertAlmostEqual(after.launch_delay-before.launch_delay, c.setting.extra)
      self.assertEqual(before, replace(after, gain=before.gain, gas_tau=before.gas_tau, launch_delay=before.launch_delay))
      self.assertEqual(before == after, c.profile in ("base", "wait"))

  def test_boundary(self):
    t = np.arange(601)/100.
    x = np.full(len(t), study.TAIL)
    result = SimpleNamespace(t=t, cols={"x": x, "v_true": np.zeros(len(t))})
    self.assertEqual(study.deadline(result, 0., 4.5, 4.5)["stage"], "overlap")
    x[450] += .001
    self.assertEqual(study.deadline(result, 0., 4.5, 4.499)["stage"], "clear")
    with self.assertRaises(ValueError):
      study.deadline(result, 0., 4.5, None)
    x[450] = rays.LINE
    self.assertEqual(study.deadline(result, 0., 4.5, None)["stage"], "overlap")
    x[450] -= .001
    self.assertEqual(study.deadline(result, 0., 4.5, None)["stage"], "before")
    for start in (3., .001):
      with self.assertRaises(ValueError):
        study.deadline(result, start, 4.5, None)

  def test_static_extension(self):
    s = depart.Continued()
    for x in (0., 15., 20., 26.):
      self.assertEqual(s.capture(170, x), s.capture(150, x))
    self.assertGreater(s.world.scene.gt[-1, 6], 1.2)


def key(row):
  return depart.Case(row["plant"], int(row["delay"]), row["profile"])


class TestDepartureEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_depart")
    cls.budgets = read("crossing_depart_budget")
    cls.table = {key(row): row for row in cls.rows}
    cls.check = {(key(row), float(row["budget_s"])): row for row in cls.budgets}

  def test_coverage_and_prior(self):
    self.assertEqual((len(self.rows), len(self.budgets)), (40, 80))
    self.assertEqual(set(self.table), set(depart.grid()))
    self.assertEqual(set(self.check), {(c, b) for c in depart.grid() for b in depart.BUDGETS})
    refs = study.baseline(ROOT)
    for case, row in self.table.items():
      before = refs[case.vehicle, case.delay, "watch"]
      if case.profile in ("base", "wait"):
        prior = refs[case.vehicle, case.delay, row["rule"]]
        for field in prior.keys() & row.keys():
          self.assertEqual(prior[field], row[field], field)
      self.assertEqual(before["release_s"], row["watch_s"])
      self.assertAlmostEqual(float(row["reference_s"]), float(before["tail_s"])-float(before["release_s"]))
      self.assertAlmostEqual(float(row["extra_s"]), float(row["elapsed_s"])-float(row["reference_s"]), delta=.000011)
      self.assertEqual([row[k] for k in ("blocked", "can_invalid", "rx_invalid")], ["0"]*3)

  def test_time_decomposition(self):
    for case, row in self.table.items():
      stamps = [float(row[k]) for k in ("stop_s", "release_s", "positive_s", "restart_s", "front_s", "tail_s")]
      self.assertTrue(all(np.diff(stamps) > 0.))
      self.assertLess(stamps[0], depart.SWITCH/100.)
      self.assertGreater(stamps[1], depart.SWITCH/100.)
      self.assertAlmostEqual(float(row["stopped_m"])+float(row["required_m"]), study.TAIL)
      parts = [float(row[k]) for k in ("to_pcm_s", "pcm_to_move_s", "move_to_front_s", "front_to_tail_s")]
      np.testing.assert_allclose(np.diff(stamps[1:]), parts, atol=.000011, rtol=0.)
      self.assertAlmostEqual(sum(parts), float(row["elapsed_s"]), delta=.00002)
      self.assertAlmostEqual(float(row["from_watch_s"])-float(row["elapsed_s"]), float(case.setting.rule == "wait"))
      self.assertEqual(row["extended"] == "True", stamps[-1] > 15.)

  def test_deadline_geometry(self):
    for (case, budget), check in self.check.items():
      row = self.table[case]
      deadline = float(check["deadline_s"])
      self.assertAlmostEqual(deadline, float(row["release_s"])+budget)
      self.assertAlmostEqual(float(check["reserve_s"]), deadline-float(row["tail_s"]), delta=.000011)
      self.assertAlmostEqual(float(check["watch_reserve_s"]), budget-float(row["from_watch_s"]), delta=.000011)
      self.assertEqual(float(check["tail_margin_m"]) > 0., check["stage"] == "clear")
      for prefix in ("", "watch_"):
        at = float(check[prefix+"deadline_s"])
        expected = "before" if at < float(row["front_s"]) else "overlap" if at <= float(row["tail_s"]) else "clear"
        self.assertEqual(check[prefix+"stage"], expected)

  def test_counterexamples(self):
    for delay in (2, 5):
      standard = depart.Case("nominal", delay, "base")
      slow = replace(standard, vehicle="slow")
      self.assertEqual(self.check[standard, 4.5]["stage"], "clear")
      self.assertEqual(self.check[slow, 4.5]["stage"], "overlap")
      self.assertEqual(self.check[replace(standard, profile="lag"), 4.5]["stage"], "overlap")
      self.assertEqual(self.check[replace(slow, profile="plus50"), 5.5]["stage"], "clear")
      near = self.check[replace(slow, profile="plus75"), 5.5]
      self.assertEqual(near["stage"], "overlap")
      self.assertAlmostEqual(float(near["reserve_s"]), -.02144, delta=.00002)
      later = self.check[replace(slow, profile="wait"), 5.5]
      self.assertEqual((later["stage"], later["watch_stage"]), ("clear", "overlap"))

  def test_deadline_totals_and_extension(self):
    for budget, key_prefix, counts in ((4.5, "", (8, 26, 6)), (5.5, "", (4, 6, 30)),
                                       (4.5, "watch_", (12, 24, 4)), (5.5, "watch_", (6, 8, 26))):
      labels = [self.check[c, budget][key_prefix+"stage"] for c in depart.grid()]
      self.assertEqual(tuple(labels.count(s) for s in ("before", "overlap", "clear")), counts)
    extended = [case for case, row in self.table.items() if row["extended"] == "True"]
    self.assertEqual(extended, [depart.Case("slow", 5, "severe")])
    self.assertAlmostEqual(float(self.table[extended[0]]["tail_s"]), 15.28632, delta=.00001)
