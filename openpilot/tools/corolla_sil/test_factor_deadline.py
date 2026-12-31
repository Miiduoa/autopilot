"""Check the isolated deadline sweep and its registration and replay controls."""
from itertools import product
import math
import unittest

import numpy as np

from openpilot.tools.corolla_sil.factor_deadline import LAGS_MS, PEOPLE, summarize, terminal
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestSweep(unittest.TestCase):
  def test_stop_tail(self):
    self.assertEqual(terminal(np.zeros(51)), 0)
    self.assertIsNone(terminal(np.zeros(50)))
    self.assertEqual(terminal(np.r_[np.zeros(80), np.ones(51)]), 80)
    self.assertIsNone(terminal(np.r_[np.zeros(80), np.ones(50)]))
    for invalid in (np.array([]), np.array([1., 0.]), np.array([np.nan]), np.ones((1, 51))):
      with self.assertRaises(ValueError):
        terminal(invalid)

  def test_exclusions_and_reopening(self):
    # Hit anywhere, pass, stop after entry, finish exactly at boundary, or stop cleanly.
    fronts = {i: np.r_[np.zeros(60), np.ones(61)] for i in range(51, 57)}
    fronts[52] *= 3.
    fronts[53] = np.r_[np.zeros(61), np.ones(60)]
    fronts[54] *= 1.7
    row = summarize(fronts, {i: i != 55 for i in fronts}, .60, 2., 51, 54)
    self.assertEqual((row["clear"], row["short"], row["clean"]), (5, 3, 2))
    self.assertTrue(row["clean_reopened"])
    self.assertAlmostEqual(row["clean_gap_m"], .7)
    self.assertEqual((row["last_clean_s"], row["clean_stop_s"]), (.56, .60))
    self.assertTrue(row["any_clean"])
    self.assertEqual(row["selected_slack_s"], .02)
    self.assertFalse(row["selected_clean"])  # positive slack alone does not imply feasibility

  def test_censored_and_missing(self):
    fronts = {51: np.ones(100)}
    row = summarize(fronts, {51: False}, .6, 3., 51, 52)
    self.assertFalse(row["any_clear"])
    for col in ("last_clean_s", "clean_gap_m", "clean_stop_s", "selected_s", "selected_clear", "any_slack_s"):
      self.assertIsNone(row[col])
    for sweep in ({}, {51: True, 53: False}, {61: True}):
      with self.assertRaises(ValueError):
        summarize(fronts, sweep, .6, 3., None, None)


class TestEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    rows = read("factor_deadline")
    cls.by = {(int(r["run"]), r["policy"], r["pose"], float(r["lag_ms"]), int(r["person"])): r for r in rows}
    assert len(rows) == len(cls.by) == 90

  def test_matrix(self):
    policies = ("original", "confirmed", "extended")
    expected = {(run, *key) for run in PEOPLE for key in product(policies, ("integrated", "gps"), LAGS_MS[run], PEOPLE[run])}
    self.assertEqual(set(self.by), expected)
    refs = {(name, int(r["run"]), r["extended"]): r for name in ("crossing_checked", "crossing_replay") for r in read(name)}
    for (run, policy, pose, ms, person), row in self.by.items():
      saved = refs["crossing_checked" if policy == "confirmed" else "crossing_replay", run, str(policy != "original")]
      for col in ("source", "seq", "method", "plant", "start", "end"):
        self.assertEqual(row[col], saved[col])
      self.assertEqual(row["any_s"], saved["wait_s"])
      self.assertEqual(row["enabled_s"], "0.51")
      if ms == 0.:
        self.assertEqual(row["contact_s"], saved["gps_contact_s" if pose == "gps" else "contact_s"])
      unshifted = self.by[run, policy, pose, 0., person]
      self.assertAlmostEqual(float(row["entry_s"]) - ms/1000., float(unshifted["entry_s"]), delta=.000011)
      self.assertEqual(row["entry_z_m"], unshifted["entry_z_m"])
      end = min(float(row["entry_s"]), float(row["contact_s"] or "inf"))
      self.assertEqual(float(row["through_s"]), math.floor(end*100.)/100.)
      self.assertEqual(int(row["starts"]), round(float(row["through_s"])*100.) - 50)

  def test_order(self):
    for r in self.by.values():
      self.assertGreaterEqual(int(r["starts"]), int(r["clear"]))
      self.assertGreaterEqual(int(r["clear"]), int(r["short"]))
      self.assertGreaterEqual(int(r["short"]), int(r["clean"]))
      previous = float(r["through_s"])
      for name in ("clear", "short", "clean"):
        count = int(r[name])
        last = r["last_" + name + "_s"]
        self.assertEqual(bool(count), bool(last))
        if count:
          self.assertLessEqual(float(last), previous)
          previous = float(last)
          extent = round(float(last) * 100.) - 50
          self.assertLessEqual(count, extent)
          self.assertEqual(r[name+"_reopened"], str(extent != count))
      if r["last_clean_s"]:
        self.assertGreater(float(r["clean_gap_m"]), 0.)
        self.assertLessEqual(float(r["clean_stop_s"]), float(r["entry_s"]))
      for name in ("any", "selected"):
        t = r[name+"_s"]
        if t:
          self.assertLessEqual(float(t), float(r["through_s"]))
          if r["last_clean_s"]:
            self.assertAlmostEqual(float(r[name+"_slack_s"]), float(r["last_clean_s"]) - float(t))
          if r["clean_reopened"] == "False":
            self.assertEqual(r[name+"_clean"], str(bool(r["last_clean_s"]) and float(t) <= float(r["last_clean_s"])))
        else:
          self.assertFalse(r[name+"_slack_s"] or r[name+"_clean"])

  def test_registered_witnesses(self):
    for r in read("occupancy_replay"):
      if r["run"] not in {"104", "111"} or not r["added_lag_ms"] or r["before"] != "original":
        continue
      run, ms = int(r["run"]), float(r["added_lag_ms"])
      if ms not in LAGS_MS[run]:
        continue
      key = (r["pose"], ms, int(r["added_person"]))
      self.assertFalse(self.by[run, "original", *key]["contact_s"])
      shifted = self.by[run, r["after"], *key]
      self.assertAlmostEqual(float(shifted["contact_s"]), float(r["added_time_s"]), delta=.000011)
      self.assertEqual(shifted["contact_type"], r["added_type"])
      self.assertEqual(shifted["contact_id"], r["added_person"])

  def test_previous_attribution_and_coarse_grid(self):
    for r in read("receipt_probe"):
      if r["run"] not in {"104", "111"} or not r["contact_s"]:
        continue
      row = self.by[int(r["run"]), "original", r["pose"], 0., int(r["person"])]
      self.assertEqual(row["selected_s"], r["chosen_start_s"])
      self.assertEqual(row["any_clear"], str(r["any_outcome"] == "0"))
      self.assertEqual(row["clear_reopened"], "False")
      self.assertLessEqual(float(r["last_clear_s"]), float(row["last_clear_s"]))
      self.assertLess(float(row["last_clear_s"]), float(r["last_clear_s"]) + .1)
    for r in read("occupancy_warnings"):
      if r["run"] == "111":
        row = self.by[111, r["policy"], "integrated", 0., 8]
        self.assertEqual(row["selected_s"], r["first_selected_s"])
        self.assertEqual(row["entry_s"], r["entry_s"])

  def test_deadlines_vs_clear_passes(self):
    original = self.by[104, "original", "integrated", 261.11089, 86]
    self.assertEqual((original["last_clear_s"], original["clear_reopened"]), ("3.64", "True"))
    self.assertEqual((original["last_clean_s"], original["selected_clear"]), ("1.81", "False"))
    for policy, t104, t111 in (("original", (1.81, 1.83), (1.94, 1.99)), ("confirmed", (1.81, 1.83), (1.94, 1.99)),
                              ("extended", (1.88, 1.91), (2.09, 2.12))):
      for i, pose in enumerate(("integrated", "gps")):
        r = self.by[104, policy, pose, 0., 86]
        self.assertEqual(float(r["last_clean_s"]), t104[i])
        self.assertEqual(r["selected_clean"], str(policy == "extended"))
        r = self.by[111, policy, pose, 0., 8]
        self.assertEqual(float(r["last_clean_s"]), t111[i])
        self.assertEqual((r["any_clean"], r["selected_clean"]), ("True", "False"))
        self.assertFalse(self.by[111, policy, pose, 0., 7]["selected_s"])
