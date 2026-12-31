"""Regression tests for private wheel observations and paired departure evidence."""
import math
from types import SimpleNamespace
import unittest

from openpilot.tools.corolla_sil import cruise_restart as cr, departure_hold as dh, lead_departure, restart_wheel as w
from openpilot.tools.corolla_sil.restart_wheel_study import boundary
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestWheel(unittest.TestCase):
  def test_limits(self):
    for value in (-1, 101, True):
      with self.assertRaises(ValueError):
        w.Fault(value)
    for value in (math.inf, math.nan, -math.inf):
      with self.assertRaises(ValueError):
        w.Fault(0, value)

  def test_delayed_flag_only(self):
    branch = w.Branch(w.Fault(2, .25))
    lead = lead_departure.Reading(1, 1., 0., 1., 0.)
    for i in range(cr.START):
      branch.step(True, True, .01, i % 5 == 0, lead)
    self.assertEqual(branch.samples[-1], (True, .01))
    for i in range(3):
      state = branch.step(True, False, 1., i == 0, lead)
      self.assertEqual(branch.samples[-1], (i < 2, 1.25))
      self.assertEqual(state.distance, 1. if i < 2 else .9875)
    self.assertEqual(branch.step(False, True, 0., True, None), dh.State(None, False))

  def test_missing_on_same_tick(self):
    lead = lead_departure.Reading(1, .01, 0., .01, 0.)
    for bias, latched in [(-2., True), (-.01, True), (0., False), (.01, False)]:
      branch = w.Branch(w.Fault(0, bias))
      for i in range(cr.START):
        branch.step(True, True, 0., i % 5 == 0, lead)
      state = branch.step(True, False, 1., True, None)
      self.assertEqual(state.latched, latched)
      self.assertEqual(state.distance is not None, latched)
      if bias == -2.:
        self.assertEqual(state.distance, .01)

  def test_offset_boundary(self):
    states = [dh.State(.04, False)]*cr.START
    speed = [0.]*cr.START+[.5, 1., 1.5]
    flags = [(True, True)]*cr.START+[(True, False)]*3
    trace = ((SimpleNamespace(cols={"vEgo": speed}), [], flags), states, [], [])
    self.assertAlmostEqual(boundary(trace, 0, cr.START+2), 1./3.)
    self.assertAlmostEqual(boundary(trace, 1, cr.START+2), .75)
    with self.assertRaises(ValueError):
      boundary(trace, 3, cr.START+2)


class TestWheelEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("restart_wheel")
    cls.table = {(r["plant"], r["world"], r["cut_s"], w.Fault(round(float(r["flag_delay_s"])*100),
                                                               float(r["bias_mps"]))): r for r in cls.rows}

  def test_design_and_references(self):
    self.assertEqual((len(self.rows), len(self.table)), (38, 38))
    self.assertEqual(set(self.table), {(v, t.case.world, str(cr.sec(t.case.cut) or ""), f)
                                       for v in cr.PLANTS for t, f in w.grid(v)})
    old = {(r["plant"], r["world"], r["cut_s"]): r for r in read("restart_reserve")
           if r["profile"] == "base" and r["mode"] == "pace"}
    count = 0
    for key, row in self.table.items():
      self.assertEqual([row[k] for k in ("can_invalid", "rx_invalid", "blocked")], ["0"]*3)
      self.assertAlmostEqual(float(row["observed_move_s"])-float(row["raw_move_s"]), float(row["flag_delay_s"]))
      self.assertAlmostEqual(float(row["prior_m"])-float(row["debit_m"]), float(row["balance_m"]), delta=.000016)
      self.assertEqual(row["end_s"], row["contact_s"] or "21.99")
      if key[-1] == w.Fault() and key[:3] in old:
        prior = old[key[:3]]
        for field in row.keys() & prior.keys():
          self.assertEqual(row[field], prior[field], field)
        count += 1
    self.assertEqual(count, 4)

  def test_same_tick_loss(self):
    for vehicle in cr.PLANTS:
      arms = w.arms(vehicle)
      low, high = arms[3:5]
      self.assertAlmostEqual(high.bias-low.bias, .01)
      for fault in arms:
        row = self.table[vehicle, "ghost", "15.0", fault]
        self.assertGreater(float(row["prior_m"]), 0.)
        self.assertEqual(float(row["bias_mps"]) > float(row["bias_limit_mps"]), fault == high)
        self.assertEqual(float(row["balance_m"]) < 0., fault == high)
        if fault == high:
          self.assertEqual((row["clear_s"], row["latched_s"], row["used"]), ("15.0", "", "0"))
          self.assertGreater(float(row["at_clear_m"]), 1.3)
          self.assertEqual(row["decision_s"], "15.0")
          self.assertLessEqual(15., float(row["delivery_s"]))
          self.assertLess(float(row["delivery_s"]), float(row["motion_s"]))
          self.assertLess(float(row["motion_s"]), float(row["contact_s"]))
          self.assertGreater(float(row["impact_kph"]), 3.)
        else:
          self.assertEqual((row["latched_s"], row["clear_s"], row["decision_s"]), ("15.0", "", ""))
          self.assertEqual(row["contact_s"], "")
          self.assertGreater(float(row["final_gap_m"]), .45)

  def test_exit_pairs(self):
    for vehicle in cr.PLANTS:
      for fault in w.arms(vehicle):
        ghost, exit_row = (self.table[vehicle, world, "15.0", fault] for world in ("ghost", "exit"))
        for field in ("probe_m", "probe_kph", "balance_m", "clear_s", "latched_s", "delivery_s", "motion_s"):
          self.assertEqual(ghost[field], exit_row[field])
        self.assertEqual((exit_row["contact_s"], exit_row["final_gap_m"]), ("", ""))
        if ghost["contact_s"]:
          self.assertTrue(exit_row["four_m_s"])
          self.assertFalse(exit_row["still_s"])
        else:
          self.assertFalse(exit_row["four_m_s"])
          self.assertEqual(exit_row["restop_s"], ghost["restop_s"])
          self.assertGreater(float(exit_row["still_s"]), 5.)

  def test_memory_without_signal_loss(self):
    for vehicle in cr.PLANTS:
      clean, delay, negative, *others = [self.table[vehicle, "roll8", "", f] for f in w.arms(vehicle)]
      self.assertEqual(delay["move_m"], clean["move_m"])
      self.assertEqual(negative["four_m_s"], clean["four_m_s"])
      self.assertTrue(clean["rearm_s"])
      self.assertAlmostEqual(float(clean["last_memory_m"]), float(clean["final_gap_m"]), delta=.001)
      if vehicle == "nominal":
        self.assertFalse(negative["clear_s"])
        self.assertLess(float(negative["last_memory_m"]), .7)
        self.assertGreater(float(negative["final_gap_m"]), 7.)
      else:
        self.assertGreater(float(negative["clear_s"]), float(clean["clear_s"])+1.)
      self.assertTrue(all(row["clear_s"] for row in others))
