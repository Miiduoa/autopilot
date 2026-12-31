"""Retain failures as regression cases, not as successful safety outcomes."""
from itertools import product
import unittest
from xml.etree import ElementTree

import numpy as np

from openpilot.tools.corolla_sil import pixel_horizon, pixel_plot, pixel_replay as pr, pixel_vacancy
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestPixelReplay(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("pixel_replay")
    cls.table = {(r["run"], r["fault"], r["mode"]): r for r in cls.rows}
    cls.samples = read("pixel_event")

  def test_grid_matches_previous_research(self):
    self.assertEqual(len(self.rows), 96)
    self.assertEqual(set(self.table), set(product(pr.view_restart.STOPS, pr.FAULTS, pr.SETTINGS)))
    count = 0
    for prior in read("continuity_replay"):
      if prior["policy"] != "monitor" or prior["fault"] not in pr.FAULTS:
        continue
      base = self.table[prior["run"], prior["fault"], "base"]
      for field in prior.keys() & base.keys():
        self.assertEqual(base[field], prior[field])
      count += 1
    self.assertEqual(count, 12)

  def test_cutoff_and_comparison(self):
    for r in self.rows:
      ref = self.table[r["run"], r["fault"], "base"]
      self.assertEqual(float(r["shared_s"]), min(float(r["until_s"]), float(ref["until_s"])))
      if r["changed_s"]:
        self.assertLessEqual(float(r["changed_s"]), float(r["shared_s"]))
        self.assertEqual(r["changed_s"], r["first_hold_s"])
      for field in ("launch_s", "move_s", "last_s", "first_s", "first_hold_s"):
        if r[field]:
          self.assertLessEqual(float(r[field]), float(r["until_s"]))
      if int(r["added"]):
        self.assertGreater(int(r["positive"]), 0)
        self.assertGreaterEqual(float(r["first_hold_s"]), float(r["stop_s"]))
      times = [float(r[k]) for k in ("contact_s", "gps_contact_s") if r[k]]
      if times:
        self.assertEqual(min(times), float(r["until_s"]))

  def test_timeline_does_not_peek_ahead(self):
    for run, fault, mode in product(pr.view_restart.STOPS, ("common", "unmarked"), pixel_plot.MODES):
      row = self.table[run, fault, mode]
      trace = [s for s in self.samples if (s["run"], s["fault"], s["mode"]) == (run, fault, mode)]
      start = {"107": 900, "104": 900, "96": 580, "84": 50}[run]
      self.assertLess(float(row["until_s"])-float(trace[-1]["t"]), .10001)
      self.assertEqual(sum(int(s["signal"]) for s in trace), int(row["positive"]))
      previous = -9999
      for s in trace:
        frame = int(s["capture"])
        self.assertEqual(frame-start, round(10*(float(s["t"])-float(row["delay_s"]))))
        if int(s["signal"]):
          previous = frame
        if int(s["extra"]):
          self.assertEqual((s["base_line"], float(s["speed"])), ("0", 0.))
          self.assertLessEqual(frame-previous, pr.SETTINGS[mode].keep)

  def test_one_second_adds_and_removes_contacts(self):
    def contacts(mode):
      return {(r["run"], r["fault"]) for r in self.rows if r["mode"] == mode and (r["contact_s"] or r["gps_contact_s"])}
    old, new = contacts("base"), contacts("one")
    self.assertEqual(len(old), 5)
    self.assertEqual(new-old, {("107", "unmarked"), ("104", "unmarked")})
    self.assertEqual(old-new, {("96", "unmarked"), ("96", "common")})
    self.assertEqual(self.table["107", "unmarked", "one"]["contact_ids"], "83")

  def test_three_seconds_has_limited_followup(self):
    rows = [r for r in self.rows if r["mode"] == "three"]
    self.assertFalse(any(r["contact_s"] or r["gps_contact_s"] for r in rows))
    occupied = [r for r in rows if int(r["occupied"]) or int(r["gps_occupied"])]
    self.assertEqual(len(occupied), 6)
    self.assertLess(max(float(r["until_s"])-float(r["launch_s"]) for r in occupied), 2.2)

  def test_rear_event_predates_perturbation(self):
    for r in self.rows:
      self.assertEqual(bool(r["rear_s"]), r["run"] == "84")
      if r["rear_s"]:
        self.assertLess(float(r["rear_s"]), float(r["stop_s"]))

  def test_extra_five_seconds(self):
    rows = read("pixel_horizon")
    self.assertEqual(len(rows), 12)
    self.assertEqual({(r["run"], r["fault"], r["mode"]) for r in rows},
                     set(product(pixel_horizon.RUNS, pixel_horizon.FAULTS, pixel_horizon.MODES)))
    for r in rows:
      prior = self.table[r["run"], r["fault"], r["mode"]]
      for name in (k[4:] for k in r if k.startswith("old_")):
        self.assertEqual(prior[name], r["old_"+name])
      if r["old_contact_s"] or r["old_gps_contact_s"]:
        self.assertEqual(r["until_s"], r["old_until_s"])
      else:
        self.assertEqual(float(r["until_s"]), float(r["prefix_s"])+5.)
      if r["run"] == "96" and r["mode"] != "base":
        self.assertFalse(r["old_launch_s"])
        self.assertGreater(float(r["launch_s"]), float(r["old_until_s"]))

  def test_vacancy_controls_have_finite_support(self):
    data = pixel_vacancy.controls(5, {"short": np.ones(3, dtype=bool)})
    np.testing.assert_array_equal(data["short"], [True]*3+[False]*2)
    with self.assertRaises(ValueError):
      pixel_vacancy.controls(2, {"short": np.ones(3, dtype=bool)})
    self.assertFalse(data["vacant"].any())
    self.assertTrue(data["stuck"].all())

  def test_warnings_after_synthetic_removal(self):
    rows = read("pixel_vacancy")
    self.assertEqual(len(rows), 12)
    for r in rows:
      self.assertEqual(float(r["baseline_s"]), 8.93)
      if r["source"] == "stuck":
        self.assertFalse(r["launch_s"] or r["move_s"] or r["delta_s"])
        self.assertEqual(int(r["warning_frames"]), 84)
      else:
        self.assertAlmostEqual(float(r["delta_s"]), float(r["launch_s"])-float(r["baseline_s"]))
        if r["source"] == "vacant":
          mode = {0.: "now", 1.: "one", 3.: "three"}[float(r["keep_s"])]
          self.assertEqual(r["launch_s"], self.table["107", "clear", mode]["launch_s"])
        else:
          _, a, b = pixel_vacancy.DONORS[r["source"]]
          self.assertEqual(int(r["warning_frames"]), b-a+1)
    self.assertEqual(max(float(r["delta_s"] or 0) for r in rows), 5.28)

  def test_figure(self):
    result = pixel_plot.render(self.rows, self.samples)
    ElementTree.fromstring(result)
    self.assertEqual(result, (ROOT/"pixel_launch.svg").read_text())
    one = self.table["107", "unmarked", "one"]
    self.assertIn(f'{float(one["impact_kph"]):.2f} km/h', result)
    self.assertFalse(one["gps_contact_s"])
