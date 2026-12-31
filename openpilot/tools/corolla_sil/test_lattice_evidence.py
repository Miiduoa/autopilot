"""Check paired evidence, the case-specific cause and independent speed integrals."""
from itertools import product
import unittest
from xml.etree import ElementTree

import numpy as np

from openpilot.tools.corolla_sil import lattice, lattice_loss, lattice_plot, lattice_report, lattice_swaps
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestGapAccounting(unittest.TestCase):
  def test_fractional_tick(self):
    # v = 2 + 3t on the entire interval
    speed = 2.+3.*np.arange(301)/100.
    for t in (0., .002, .01, 1.1015, 2.99999, 3.):
      self.assertAlmostEqual(lattice_loss.distance(speed, t), 2.*t+1.5*t*t, places=12)
    for bad in (-.1, 3.1, np.inf, np.nan):
      with self.assertRaises(ValueError):
        lattice_loss.distance(speed, bad)

  def test_additive_distances_and_signs(self):
    lead = np.arange(201)*.01
    rear = np.ones(201)
    delayed = np.zeros(201)
    self.assertEqual(lattice_loss.budget(lead, delayed, rear, 1.), {"lag_m": -.5, "limits_m": 1., "gap_m": 9.5})


class TestLatticeEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.data = read("lattice_replay")
    cls.trials = {(r["run"], r["profile"]): r for r in cls.data}
    cls.pairs = read("lattice_pairs")
    cls.swaps = {r["mode"]: r for r in read("lattice_swaps")}
    cls.events = read("lattice_event")

  def test_factorial_and_reference(self):
    old = {r["run"]: r for r in read("view_replay") if r["profile"] == "live40"}
    self.assertEqual(len(old), 72)
    self.assertEqual(len(self.data), 288)
    self.assertEqual(set(self.trials), set(product(old, lattice_report.ARMS)))
    for run, row in old.items():
      actual = self.trials[run, "live40"]
      for k in lattice_report.FIELDS:
        self.assertEqual(actual[k], row[k])
    self.assertEqual(len(self.pairs), 288)
    self.assertEqual({(r["run"], (r["base"], r["other"])) for r in self.pairs}, set(product(old, lattice_report.PAIRS)))

  def test_horizons_and_rear_truncation(self):
    for r in self.data:
      end = min([.1*(int(r["end"])-int(r["start"])), *[float(r[k]) for k in ("contact_s", "gps_contact_s") if r[k]]])
      self.assertAlmostEqual(float(r["until_s"]), end)
      self.assertLessEqual(float(r["last_tick_s"]), end+1e-5)
      self.assertLess(end-float(r["last_tick_s"]), .01001)
      for delay in ("10", "15", "20"):
        if hit := r["d"+delay+"_contact_s"]:
          self.assertLessEqual(float(hit), float(r["last_tick_s"])+1e-5)
      self.assertEqual(bool(r["d15_contact_s"]), float(r["d15_min_gap_m"]) == 0.)
      self.assertLessEqual(int(r["extra_reports"]), int(r["received"]))
      if not r["profile"].startswith("env"):
        self.assertEqual(int(r["extra_reports"]), 0)
    for r in self.pairs:
      a, b = [self.trials[r["run"], r[k]] for k in ("base", "other")]
      self.assertEqual(float(r["common_s"]), min(float(a["until_s"]), float(b["until_s"])))
      if r["line_s"]:
        self.assertGreaterEqual(float(r["line_s"]), float(a["delay_s"]))

  def test_braking_screen_uses_both_sets_of_25_offsets(self):
    reference = {(r["seq"], r["start"], r["plant"]): r for r in read("focus_control")}
    for r in self.data:
      ref = reference[r["seq"], r["start"], r["plant"]]
      clear = ref["contact_mask"]+ref["gps_contact_mask"] == "0"*50
      self.assertEqual(clear, r["empty_clear"] == "True")
      self.assertEqual(clear and float(r["peak_common"]) >= 2., r["check_braking"] == "True")

  def test_equal_rear_totals_conceal_opposite_failures(self):
    grouped = [r for r in self.data if (r["seq"], r["start"]) == ("13", "279")]
    self.assertEqual(len(grouped), 24)
    for r in grouped:
      if r["profile"] in ("live40", "dense"):
        slow = r["plant"] == "slow"
        self.assertEqual(bool(r["d15_contact_s"]), slow == (r["profile"] == "live40"))
        self.assertFalse(r["contact_s"] or r["gps_contact_s"])

  def test_combinations_and_single_coordinate_interventions(self):
    self.assertEqual(set(self.swaps), set(lattice_swaps.MODES))
    for pattern in lattice_swaps.PATTERNS:
      self.assertEqual(bool(self.swaps[pattern]["d15_contact_s"]), pattern[0] == "1")
    for k in ("2left", "2top", "1left", "1top", "1both"):
      self.assertFalse(self.swaps[k]["d15_contact_s"])
    self.assertAlmostEqual(float(self.swaps["2both"]["d15_contact_s"]), 4.89424)
    for k in ("x", "y", "xy"):
      self.assertTrue(self.swaps[k]["d15_contact_s"])
    for mode, name in (("2222", "live40"), ("1111", "dense")):
      for k in ("wait_s", "stop_s", "restarts", "d15_min_gap_m", "d15_contact_s", "d15_closing_kph"):
        self.assertEqual(self.swaps[mode][k], self.trials[lattice.TARGET, name][k])

  def test_depth_choice_at_third_capture(self):
    rows = read("lattice_trace")
    self.assertEqual(len(rows), 48)
    trace = {(r["profile"], int(r["frame"]), int(r["track"])): r for r in rows}
    for r in rows:
      self.assertLessEqual(float(r["lower_m"]), float(r["x_m"]))
      self.assertLessEqual(float(r["x_m"]), float(r["upper_m"]))
    fine = trace["dense", 279, 4]
    self.assertGreater(float(fine["x_m"]), 1.2)
    self.assertLess(float(fine["lower_m"]), 1.2)
    self.assertEqual(fine["selected"], "False")
    self.assertEqual(trace["env1", 279, 4]["selected"], "True")
    for track in (3, 4):
      self.assertEqual(trace["dense", 281, track]["taller"], "True")
    third = trace["dense", 281, 3]
    self.assertAlmostEqual(float(third["depth_m"])-1.8, float(third["line_at_receipt_m"]), places=4)

  def test_close_or_hit_budget(self):
    budgets = read("lattice_budget")
    self.assertEqual(len(budgets), 24)
    for r in budgets:
      trial = self.trials[r["run"], r["profile"]]
      self.assertEqual(r["end_s"], trial["d15_contact_s"] or trial["d15_closest_s"])
      self.assertEqual(r["contact"] == "True", bool(trial["d15_contact_s"]))
      for row in (r, *[s for s in self.events if s["profile"] == r["profile"] and r["run"] == lattice.TARGET]):
        gap = 10.-float(row["lag_m"])-float(row["limits_m"])
        self.assertAlmostEqual(gap, float(row["gap_m"]), delta=1.51e-5)
      self.assertEqual(float(r["gap_m"]), float(trial["d15_min_gap_m"]))
      if r["run"] == lattice.TARGET:
        last = [s for s in self.events if s["profile"] == r["profile"]][-1]
        self.assertEqual(last["t"], r["end_s"])
        if r["contact"] == "True":
          self.assertAlmostEqual(float(last["rear_kph"])-float(last["lead_kph"]), float(r["closing_kph"]), places=4)

  def test_graph_from_saved_tables(self):
    actual = lattice_plot.render(list(self.swaps.values()), self.events)
    ElementTree.fromstring(actual)
    self.assertEqual((ROOT/"lattice_event.svg").read_text(), actual)
