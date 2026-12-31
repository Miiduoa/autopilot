"""Check stored late-contact failures, censoring, matched inputs and unrounded results."""
from itertools import product
import unittest
from xml.etree import ElementTree

from openpilot.tools.corolla_sil import cruise_restart as cr, restart_curves as curves, restart_plot, restart_reserve as rr
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


def key(row):
  return tuple(row[k] for k in ("plant", "profile", "mode", "world", "cut_s"))


def index(t):
  return t.vehicle, t.profile, t.mode, t.case.world, "" if t.case.cut is None else str(t.case.cut/100.)


class TestRestartEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.main = read("restart_reserve")
    cls.recorded = read("restart_recorded")
    cls.alternate = read("restart_alternate")
    cls.rows = cls.main + cls.recorded
    cls.table = {key(r): r for r in cls.main}
    cls.hypothesis = {key(r): r for r in cls.alternate}

  def test_design(self):
    self.assertEqual(len(self.main), 108)
    self.assertEqual(set(self.table), {index(t) for t in rr.grid()})
    self.assertEqual(len(self.alternate), 72)
    self.assertEqual(set(self.hypothesis), {k for k in self.table if k[3] == "roll8"})
    self.assertEqual(len(self.recorded), 32)
    self.assertEqual({(key(r), r["segment"], r["onset"]) for r in self.recorded},
                     {(index(t), str(c.segment), str(c.onset)) for t, c in curves.grid()})

  def test_approach_and_authority(self):
    for row in self.rows:
      v = row["plant"]
      self.assertEqual([row[k] for k in ("can_invalid", "rx_invalid", "blocked")], ["0"]*3)
      self.assertEqual((row["stop_s"], row["stop_gap_m"]), ("6.67", "4.10599") if v == "nominal" else ("6.57", "3.27677"))
      self.assertEqual(row["end_s"], row["contact_s"] or "21.99")
      self.assertEqual(bool(row["impact_kph"]), bool(row["contact_s"]))
      self.assertEqual(int(row["cap_ticks"]) > 0, bool(row["first_cap_s"]))
      if row["first_cap_s"]:
        self.assertGreater(float(row["first_cap_s"]), 10.)
        self.assertEqual(row["mode"], "pace")
      if row["contact_s"]:
        self.assertEqual((row["terminal_stop"], row["final_gap_m"]), ("False", "0.0"))
      else:
        self.assertEqual(row["terminal_stop"] == "True", float(row["last_kph"]) == 0.)

  def test_prior_results(self):
    controls = {(r["plant"], r["world"], r["cut_s"]): r for r in read("brake_choice")+read("brake_sweep")
                if r["method"] == "receipt" and not r["return_s"]}
    found = 0
    for row in self.main:
      k = row["plant"], row["world"], row["cut_s"]
      if row["mode"] == "receipt" and row["profile"] == "base" and k in controls:
        for field in (row.keys() & controls[k].keys())-{"delay_s"}:
          self.assertEqual(row[field], controls[k][field])
        self.assertEqual(row["launch_wait_s"], controls[k]["delay_s"])
        found += 1
    self.assertEqual(found, 8)

  def test_post_stop_parameters(self):
    for t in rr.grid():
      r = self.table[index(t)]
      p = t.after_stop()
      self.assertEqual(tuple(float(r[k]) for k in ("delay_s", "lag_s", "launch_wait_s")), (p.brake_delay, p.brake_tau, p.launch_delay))

  def test_fourteen_second_loss(self):
    for vehicle, profile in product(cr.PLANTS, rr.PROFILES):
      reference, pace = [self.table[vehicle, profile, m, "ghost", "14.0"] for m in rr.MODES]
      self.assertEqual(bool(reference["contact_s"]), profile in ("delay", "lag", "both", "early"))
      self.assertEqual(pace["terminal_stop"], "True")
      self.assertGreater(float(pace["final_gap_m"]), 1.)
      self.assertLess(float(pace["at_kph"]), float(reference["at_kph"]))
      self.assertLess(float(pace["at_m"]), float(reference["at_m"]))
    self.assertEqual(self.table["slow", "base", "receipt", "ghost", "14.0"]["final_gap_m"], "0.09334")
    self.assertAlmostEqual(float(self.table["slow", "delay", "receipt", "ghost", "14.0"]["impact_kph"]), 3.1413, places=4)

  def test_physical_vs_rescored(self):
    twins = read("restart_twins")
    self.assertEqual(len(twins), 36)
    self.assertEqual({key(r) for r in twins}, {k for k in self.table if k[3] != "roll8"})
    for twin in twins:
      row = self.table[key(twin)]
      self.assertEqual(twin["paired_to"], "roll8")
      self.assertEqual(twin["contact"], str(bool(row["contact_s"])))
      if row["world"] == "exit":
        self.assertEqual(row["terminal_stop"], "True")
        self.assertEqual(row["final_gap_m"], "")
      else:
        alt = self.hypothesis[(*key(row)[:3], "roll8", row["cut_s"])]
        for field in ("impact_kph", "contact_s"):
          self.assertEqual(alt[field], row[field])
        self.assertEqual(alt["gap_m"], row["final_gap_m"])

  def test_feedback_comparisons(self):
    for row in self.alternate:
      if row["profile"] == "base":
        for field in ("contact_s", "gap_m", "impact_kph", "end_kph"):
          self.assertEqual(row[field], row["fixed_"+field])
        self.assertFalse(row["feedback_s"] or row["response_s"])
      if row["feedback_s"]:
        self.assertGreater(float(row["feedback_s"]), float(row["response_s"]))
    example = self.hypothesis["slow", "delay", "receipt", "roll8", "14.0"]
    self.assertGreater(float(example["fixed_impact_kph"]), float(example["impact_kph"]))

  def test_causal_order(self):
    diffs = read("restart_changes")
    self.assertEqual(len(diffs), 70)
    actual = {(key(r), r["segment"], r["onset"]): r for r in diffs}
    self.assertEqual(len(actual), len(diffs))
    for r in self.rows:
      if r["mode"] != "pace":
        continue
      d = actual[key(r), r.get("segment", ""), r.get("onset", "")]
      self.assertEqual(d["first_cap_s"], r["first_cap_s"])
      if d["first_cap_s"]:
        self.assertGreater(float(d["base_at_cap"]), float(d["new_at_cap"]))
        self.assertIn(d["new_at_cap"], ("0.55", "0.0"))
      if d["command_s"]:
        self.assertGreaterEqual(float(d["command_s"]), float(d["first_cap_s"]))
      if d["delivery_s"]:
        self.assertGreaterEqual(float(d["delivery_s"]), float(d["command_s"]))
        self.assertEqual(round(100*float(d["delivery_s"])) % 3, 0)
      if d["motion_s"]:
        self.assertGreater(float(d["motion_s"]), float(d["delivery_s"]))

  def test_followers(self):
    rows = read("restart_rear")
    grid = set(product(cr.PLANTS, rr.PROFILES, rr.MODES, (".5", "1.5"), (".75", "2.5")))
    self.assertEqual(len(rows), 96)
    for row in rows:
      grid.remove((row["plant"], row["profile"], row["mode"], row["reaction_s"].lstrip("0"), row["brake"].lstrip("0")))
      for group in ("same", "original"):
        self.assertEqual(bool(row[group+"_contact_s"]), float(row[group+"_loss_m"]) >= 1.)
        self.assertEqual(bool(row[group+"_contact_s"]), bool(row[group+"_kph"]))
      if row["mode"] == "receipt":
        for field in ("loss_m", "contact_s", "kph"):
          self.assertEqual(row["same_"+field], row["original_"+field])
    self.assertFalse(grid)

  def test_figure(self):
    rows = read("restart_detail")
    self.assertEqual(len(rows), 4*104-12)
    svg = restart_plot.render(rows, self.main)
    self.assertEqual(svg, (ROOT/"restart_delay.svg").read_text())
    ElementTree.fromstring(svg)
    with self.assertRaises(ValueError):
      restart_plot.render(rows[:-1], self.main)

  def test_no_loss_failure_and_feedback_reversal(self):
    for mode in rr.MODES:
      entries = [r for r in self.alternate if r["mode"] == mode]
      counts = [sum(bool(r["contact_s"]) for r in entries if r["cut_s"] == s) for s in ("", "14.0", "14.2")]
      self.assertEqual(counts, [12, 8, 10] if mode == "receipt" else [12, 0, 0])
    example = self.hypothesis["nominal", "late", "pace", "roll8", ""]
    self.assertEqual((example["fixed_gap_m"], example["impact_kph"]), ("0.16402", "1.96646"))

  def test_real_speed_cues_and_contact_endpoint(self):
    for r in self.rows:
      self.assertGreaterEqual(float(r["peak_kph"]), float(r["impact_kph"] or 0.))
      self.assertEqual((r["relaunch_s"], r["rest_positive"]), ("", "0"))
    for r in self.recorded:
      self.assertEqual(bool(r["contact_s"]), r["segment"] in ("48", "255") and r["mode"] == "receipt")
      self.assertEqual(bool(r["launch_s"]), r["segment"] != "400")
      if r["segment"] == "400":
        self.assertEqual(r["negative"], "12")
        self.assertGreater(float(r["mismatch_m"]), 3.)
    self.assertEqual(min(float(r["final_gap_m"]) for r in self.recorded if r["mode"] == "pace"), .13649)

  def test_rear_assumption_reversal(self):
    data = read("restart_rear")
    key_fields = ("plant", "profile", "reaction_s", "brake")
    old, new = [{tuple(r[k] for k in key_fields): r for r in data if r["mode"] == m} for m in rr.MODES]
    self.assertEqual(old.keys(), new.keys())
    a = {k for k in old if old[k]["same_contact_s"]}
    b = {k for k in new if new[k]["same_contact_s"]}
    c = {k for k in new if new[k]["original_contact_s"]}
    self.assertEqual((len(a), len(b), len(c)), (38, 24, 40))
    self.assertEqual((len(c-a), len(a-c)), (3, 1))
