"""Reconcile all published stop, departure and contact outcomes. Expected collisions are retained."""
from itertools import product
import math
import unittest
from xml.etree import ElementTree

from openpilot.tools.corolla_sil import cruise_restart as cr, lead_departure as ld, lead_evidence as ev
from openpilot.tools.corolla_sil import lead_plot, lead_stability as st
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestDepartureEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("lead_departure")
    cls.table = {(r["plant"], r["trial"], r["mode"]): r for r in cls.rows}
    cls.pairs = read("lead_twins")

  def test_matrix_and_original_fields(self):
    self.assertEqual(len(self.rows), 108)
    self.assertEqual(set(self.table), set(product(cr.PLANTS, ld.CASES, ld.MODES)))
    controls = [r for r in read("cruise_restart") if r["acc_type"] == "1" and r["trial"] in ld.STANDARD]
    self.assertEqual(len(controls), 16)
    for ref in controls:
      row = self.table[ref["plant"], ref["trial"], "base"]
      for k in ref.keys() & row.keys():
        self.assertEqual(row[k], ref[k])

  def test_safety_and_stop_boundaries(self):
    for r in self.rows:
      self.assertEqual((r["blocked"], r["rx_invalid"], r["can_invalid"]), ("0", "0", "0"))
      self.assertEqual(r["stop_s"], {"nominal": "6.67", "slow": "6.57"}[r["plant"]])
      self.assertEqual(r["rolling_ticks"], "0")
      self.assertEqual(r["end_s"], r["contact_s"] or "21.99")
      self.assertEqual(bool(r["launch_s"]), float(r["move_m"]) > 0.)
      self.assertEqual(bool(r["contact_s"]), bool(r["impact_kph"]))
      self.assertEqual(bool(r["first_extra_s"]), int(r["extra_ticks"]) > 0)
      if r["first_extra_s"]:
        self.assertNotEqual(r["mode"], "base")
        self.assertGreaterEqual(float(r["first_extra_s"]), 10.)
        self.assertLessEqual(float(r["last_extra_s"]), float(r["end_s"]))
      if r["contact_s"]:
        self.assertEqual(float(r["min_gap_m"]), 0.)
        self.assertLess(float(r["launch_s"]), float(r["contact_s"]))

  def test_costs_of_holding_when_leads_depart(self):
    for mode, counts in zip(ld.MODES, ((28, 14, 12), (16, 6, 10), (4, 2, 2)), strict=True):
      rows = [r for r in self.rows if r["mode"] == mode]
      feasible = [r for r in rows if r["trial"] in ("empty", "roll8", "move250", "move350", "far", "reuse")]
      self.assertEqual(len(feasible), 12)
      self.assertEqual((sum(bool(r["launch_s"]) for r in rows), sum(bool(r["contact_s"]) for r in rows),
                        sum(bool(r["launch_s"]) for r in feasible)), counts)

  def test_extend_every_unfinished_moving_trial(self):
    expected = {k for k, r in self.table.items() if not r["contact_s"] and r["terminal_stop"] == "False"}
    rows = read("lead_extended")
    self.assertEqual(len(rows), 10)
    self.assertEqual({(r["plant"], r["trial"], r["mode"]) for r in rows}, expected)
    for row in rows:
      previous = self.table[row["plant"], row["trial"], row["mode"]]
      for field in ("launch_s", "positive_s", "first_extra_s", "stop_gap_m"):
        self.assertEqual(row[field], previous[field])
      self.assertEqual(row["end_s"], "31.99")
      self.assertGreater(float(row["at_2199_kph"]), 0.)
      self.assertFalse(row["contact_s"])
      self.assertEqual(row["terminal_stop"], str(row["trial"] != "empty"))
      self.assertEqual(bool(row["restop_s"]), row["trial"] != "empty")

  def test_ambiguous_pairs(self):
    self.assertEqual(len(self.pairs), 42)
    self.assertEqual({(r["plant"], r["mode"], (r["a"], r["b"])) for r in self.pairs},
                     set(product(cr.PLANTS, ld.MODES, ev.PAIRS)))
    for r in self.pairs:
      a, b = (self.table[r["plant"], r[k], r["mode"]] for k in ("a", "b"))
      ticks = int(r["common_ticks"])
      self.assertEqual((ticks+4)//5, int(r["same_packets"]))
      self.assertEqual((r["a_contact"], r["b_contact"]), (str(bool(a["contact_s"])), str(bool(b["contact_s"]))))
      if (r["a"], r["b"]) in ld.TWINS:
        self.assertEqual(r["through_end"], "True")
        self.assertFalse(r["different_input_s"])
        self.assertEqual(a["launch_s"], b["launch_s"])
        self.assertIn(r["different_gap_s"], ("10.0", "10.01"))
        self.assertGreater(ticks, 1000)
      else:
        self.assertEqual(r["through_end"], "False")
        self.assertEqual(r["different_input_s"], "12.3" if r["b"] == "cut" else "12.5")
        self.assertEqual(ticks, round(float(r["different_input_s"])*100))

  def test_blank_costs_and_hidden_lead(self):
    for vehicle in cr.PLANTS:
      for mode in ld.MODES:
        empty, blind, far, hidden, reused, swap = (self.table[vehicle, k, mode] for k in ("empty", "blind", "far", "hidden", "reuse", "swap"))
        self.assertFalse(empty["final_gap_m"])
        self.assertEqual(bool(blind["contact_s"]), mode == "base")
        self.assertEqual(bool(empty["launch_s"]), mode == "base")
        for open_lane, obscured in ((far, hidden), (reused, swap)):
          self.assertEqual(bool(obscured["contact_s"]), mode != "path")
          self.assertEqual(bool(open_lane["launch_s"]), mode != "path")
          self.assertFalse(open_lane["contact_s"])

  def test_reconstruction_does_not_identify_the_true_world(self):
    for vehicle, mode in product(cr.PLANTS, ld.MODES):
      true = self.table[vehicle, "roll8", mode]
      ghost = self.table[vehicle, "ghost", mode]
      self.assertEqual(ghost["positive_s"], true["positive_s"])
      self.assertEqual(ghost["launch_s"], true["launch_s"])
      self.assertEqual(ghost["extra_ticks"], "0")
      self.assertTrue(ghost["contact_s"])
      self.assertFalse(true["contact_s"])
    twin, = [r for r in self.pairs if r["a"] == "roll8" and r["mode"] == "base" and r["plant"] == "nominal"]
    self.assertEqual((twin["common_ticks"], twin["same_packets"]), ("1422", "285"))

  def test_short_dropouts_and_first_contact(self):
    for vehicle in cr.PLANTS:
      for mode in ("pair", "path"):
        for case in ("both150", "both250", "both350", "blind", "cut"):
          row = self.table[vehicle, case, mode]
          self.assertFalse(row["launch_s"])
          self.assertFalse(row["contact_s"])
          self.assertGreater(int(row["extra_ticks"]), 0)
      for case in ("move250", "move350"):
        self.assertFalse(self.table[vehicle, case, "path"]["launch_s"])
        self.assertTrue(self.table[vehicle, case, "pair"]["launch_s"])
    self.assertEqual(self.table["nominal", "both250", "base"]["impact_kph"], "6.96966")
    self.assertEqual(self.table["slow", "both250", "base"]["impact_kph"], "2.11473")
    self.assertTrue(self.table["nominal", "cut", "base"]["contact_s"])
    self.assertFalse(self.table["slow", "cut", "base"]["contact_s"])

  def test_figure_and_grid_are_linked(self):
    names = [name for _, group in lead_plot.GROUPS for name, _ in group]
    self.assertCountEqual(names, ld.CASES)
    rendered = lead_plot.render(self.rows)
    self.assertEqual((ROOT/"lead_matrix.svg").read_text(encoding="utf-8"), rendered)
    self.assertEqual(ElementTree.fromstring(rendered).attrib["role"], "img")
    self.assertIn("碰 6.97", rendered)
    self.assertIn("起 11.34", rendered)
    with self.assertRaises(ValueError):
      lead_plot.render(self.rows[:-1])


class TestStabilityEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("lead_stability")
    cls.table = {(r["plant"], r["trial"], r["mode"], r["cut_s"]): r for r in cls.rows}

  def test_coverage_and_continuous_observations(self):
    expected = {(v, scene, mode, "" if cut is None else str(cut/100.)) for v in cr.PLANTS
                for scene, mode, cut in product(st.TRIALS, st.RULES, (*st.CUTS, st.MICRO[v]))}
    self.assertEqual(len(self.rows), 72)
    self.assertEqual(set(self.table), expected)
    for ref in read("lead_departure"):
      if ref["mode"] in st.RULES and ref["trial"] in st.TRIALS:
        row = self.table[ref["plant"], ref["trial"], ref["mode"], ""]
        for k in ref:
          self.assertEqual(row[k], ref[k])

  def test_equal_departures_and_distinct_outcomes(self):
    for key, row in self.table.items():
      v, case, mode, cut = key
      self.assertEqual(row["motion_s"], row["launch_s"])
      self.assertEqual(row["launch_s"], self.table[v, "ghost", mode, cut]["launch_s"])
      self.assertEqual(row["probe"], str(cut == str(st.MICRO[v]/100.)))
      if cut:
        stopped = not row["first_wheel_s"] or float(cut) < float(row["first_wheel_s"])
        self.assertEqual(row["at_cut_stopped"], str(stopped))
        speed = float(row["at_cut_kph"])
        self.assertTrue(math.isfinite(speed) and speed >= 0.)
        self.assertEqual(speed > 0., bool(row["motion_s"]) and float(row["motion_s"]) <= float(cut))
      if not cut:
        self.assertEqual(bool(row["contact_s"]), case == "ghost")
      if row["rolling_ticks"] != "0":
        self.assertGreater(float(row["rolling_max_kph"]), 0.)

  def test_loss_matrix_includes_unproductive_stops(self):
    for mode, totals in zip(st.RULES, ((2, 4, 4, 4, 4), (2, 2, 2, 4, 4), (2, 0, 0, 2, 4)), strict=True):
      for cut, count in zip(st.CUTS, totals, strict=True):
        key = "" if cut is None else str(cut/100.)
        rows = [self.table[v, case, mode, key] for v, case in product(cr.PLANTS, st.TRIALS)]
        self.assertEqual(sum(bool(r["contact_s"]) for r in rows), count)
        if cut is not None:
          self.assertEqual(sum(bool(r["launch_s"]) for r in rows), count)
          self.assertEqual(sum(not r["launch_s"] and r["trial"] == "roll8" for r in rows), (4-count)//2)

  def test_loss_timing(self):
    for case in st.TRIALS:
      self.assertTrue(self.table["nominal", case, "path", "11.4"]["contact_s"])
      self.assertFalse(self.table["slow", case, "path", "11.4"]["launch_s"])
      self.assertFalse(self.table["nominal", case, "progress", "11.4"]["launch_s"])
      self.assertTrue(self.table["nominal", case, "progress", "11.75"]["contact_s"])

  def test_wheel_motion_at_the_first_update(self):
    rows = read("lead_event")
    self.assertEqual(len(rows), 369)
    for vehicle, rule in product(cr.PLANTS, st.RULES):
      cut = st.MICRO[vehicle]
      trace = [r for r in rows if (r["plant"], r["mode"]) == (vehicle, rule) and float(r["cut_s"]) == cut/100.]
      self.assertEqual([round(float(r["t"])*100) for r in trace], list(range(cut-10, cut+31)))
      reference = self.table[vehicle, "ghost", rule, str(cut/100.)]
      self.assertEqual(trace[10]["speed"], reference["at_cut_kph"])
      self.assertEqual(trace[10]["wheel_stop"], "1")
      for i, r in enumerate(trace):
        self.assertEqual(int(r["both_seen"]), int(i < 10))
        if int(r["added"]):
          self.assertEqual((r["wheel_stop"], r["original"]), ("1", "0"))
      if rule != "progress":
        self.assertGreater(float(trace[10]["speed"]), 0.)
      else:
        self.assertEqual(float(trace[10]["speed"]), 0.)

  def test_stop_request_before_motion_does_not_prevent_travel(self):
    rows = read("lead_event")
    ticks = {round(float(r["t"])*100): r for r in rows
             if (r["plant"], r["mode"], r["cut_s"]) == ("nominal", "progress", "11.75")}
    self.assertEqual(set(ticks), set(range(1165, 1206)))
    self.assertEqual([ticks[1175][k] for k in ("original", "hold", "added", "sent", "wheel_stop")], ["1", "1", "0", "0", "1"])
    self.assertEqual(float(ticks[1175]["speed"]), 0.)
    self.assertLess(float(ticks[1175]["accel_cmd"]), 0.)
    self.assertEqual([i for i in range(1175, 1183) if ticks[i]["sent"] == "1"], [1176, 1179, 1182])
    self.assertEqual([float(ticks[i]["pcm"]) for i in (1176, 1179, 1182)], [.776, .655, .534])
    self.assertEqual((ticks[1182]["wheel_stop"], ticks[1182]["hold"], ticks[1182]["original"]), ("0", "0", "1"))
    self.assertEqual([ticks[i]["lead_one"] for i in (1175, 1189, 1190)], ["1", "1", "0"])
    self.assertEqual([ticks[1197][k] for k in ("sent", "permit", "original")], ["1", "1", "1"])
    self.assertLess(float(ticks[1197]["pcm"]), 0.)
    self.assertEqual([ticks[1200][k] for k in ("sent", "original")], ["1", "0"])
    self.assertGreater(float(ticks[1200]["pcm"]), 0.)
    for scene in st.TRIALS:
      record = self.table["nominal", scene, "progress", "11.75"]
      self.assertEqual([record[k] for k in ("motion_s", "first_wheel_s", "brake_s", "speed_01ms_s", "travel_10cm_s")],
                       ["11.79", "11.82", "11.97", "12.3", "12.66"])
      self.assertGreater(float(record["contact_s"]), 12.66)
      self.assertGreater(float(record["impact_kph"]), 14.)
