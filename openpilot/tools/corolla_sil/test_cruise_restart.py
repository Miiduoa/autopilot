"""Checks on the desktop stop-and-go protocol and the reported outcomes."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import cruise_restart as experiment
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestProtocol(unittest.TestCase):
  def test_true_lead_position_is_independent_of_the_fault(self):
    for trial in experiment.cases():
      scene = trial.scenario()
      lead, = scene.targets
      self.assertEqual(lead.x0, 11.)
      self.assertEqual([lead.v(t) for t in (0, 1, 4, 10, 12, 14)], [5., 5., 0., 0., trial.distance/2., 0.])
      self.assertAlmostEqual(lead.travelled(10), 12.5)
      self.assertAlmostEqual(lead.travelled(14), 12.5+trial.distance)
      self.assertEqual(lead.travelled(14), lead.travelled(22))
      self.assertFalse(scene.model_foresees or scene.e2e_brakes_for_targets)

  def test_invalid_faults(self):
    with self.assertRaises(ValueError):
      experiment.Trial("bad", distance=True)
    with self.assertRaises(ValueError):
      experiment.run(experiment.Trial("still"), 0, "slow")
    for ticks in (0, -5, 7, 1210, True):
      with self.assertRaises(ValueError):
        experiment.Trial("bad", dropout="vision", ticks=ticks)
    with self.assertRaises(ValueError):
      experiment.Trial("bad", signal="flag")
    with self.assertRaises(ValueError):
      experiment.Trial("bad", signal="off", when="restart")
    with self.assertRaises(ValueError):
      experiment.Trial("bad", 8, "both", 150, "off", "restart")

  def test_no_hidden_lead_geometry_or_cross_channel_change(self):
    for missing in ("both", "radar", "vision"):
      loop = object.__new__(experiment.Loop)
      loop.test = experiment.Trial("data", dropout=missing, ticks=150)
      loop.sc = loop.test.scenario()
      target, = loop.sc.targets
      loop.car = experiment.sim.SimulatedCorolla()
      loop.car.plant.x = 19.
      loop.radar_since, loop.vision_since = {target: 0.}, {target: 0.}
      loop.track_ids, loop.vision_a_tau = {}, {}
      for i in (995, 1000, 1145, 1150):
        loop.car.frame = i
        rr, model = loop._perceive(i/100., 0., 0., [(target, 4.5, 0.)])
        during = 1000 <= i < 1150
        self.assertEqual(len(rr.points), int(not during or missing == "vision"))
        hidden = during and missing != "radar"
        self.assertEqual(model.leadsV3[0].prob, 0. if hidden else 1.)
        self.assertEqual(model.leadsV3[0].x[0] == 0., hidden)

  def test_synthetic_lockout_does_not_force_pcm_withdrawal(self):
    loop = object.__new__(experiment.Loop)
    loop.test = experiment.Trial("status", signal="flag", when="approach")
    loop.car = experiment.sim.SimulatedCorolla(2.)
    loop.car.frame = 101
    loop.when = None

    def report(self, t):
      return self.car.lockout

    with patch.object(experiment.sim.ClosedLoop, "_frames", report):
      self.assertFalse(loop._frames(1.01))
      loop.car.plant.v = 1.99
      loop.car.frame += 1
      self.assertTrue(loop._frames(1.02))
      self.assertEqual(loop.when, 102)
      self.assertFalse(loop.car.lockout)
    with patch.object(experiment.sim.ClosedLoop, "_frames", side_effect=RuntimeError):
      with self.assertRaises(RuntimeError):
        loop._frames(1.02)
    self.assertFalse(loop.car.lockout)

  def test_subsample_collision_time_and_velocity(self):
    for before, after in ((0., .02), (.02, 0.), (2., 2.), (1., 1.01), (2., 1.98)):
      a = (after-before)/.01
      for t in (.0001, .0027, .01):
        gap = t*(before+.5*a*t)
        offset, velocity = experiment.contact(gap, before, after)
        self.assertAlmostEqual(offset, t)
        self.assertAlmostEqual(velocity, before+a*t)
    for invalid in ((0., 1., 1.), (.02, 1., 1.), (.001, -.1, 1.), (.001, 0., 0.), (.001, 1., np.inf)):
      with self.assertRaises(ValueError):
        experiment.contact(*invalid)


def indexed(rows):
  grid = {(r["plant"], int(r["acc_type"]), r["trial"]): r for r in rows}
  if len(rows) != len(grid):
    raise ValueError("Duplicate replay key")
  return grid


class TestEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = indexed(read("cruise_restart"))
    cls.tail = indexed(read("cruise_restart_tail"))

  def test_complete_grid_and_safety(self):
    cases = {trial.name: trial for trial in experiment.cases()}
    self.assertEqual(len(self.rows), 56)
    self.assertEqual(set(self.rows), set(product(experiment.PLANTS, (1, 2), cases)))
    for (_, _, name), row in self.rows.items():
      case = cases[name]
      self.assertEqual(int(row["lead_m"]), case.distance)
      self.assertEqual(row["missing"], case.dropout)
      self.assertEqual(float(row["duration_s"] or 0.), case.ticks/100.)
      self.assertEqual(bool(row["fault_s"]), bool(case.signal or case.dropout))
      self.assertEqual(row["pcm_standstill"], "0")
      if row["stop_s"]:
        self.assertGreater(int(row["wheel_zero"]), 0)
      for key in ("blocked", "can_invalid", "rx_invalid"):
        self.assertEqual(row[key], "0")

  def test_time_and_distance_consistency(self):
    for row in [*self.rows.values(), *self.tail.values()]:
      for key, value in row.items():
        if key.endswith("_s") and value and key != "duration_s":
          self.assertLessEqual(float(value), float(row["end_s"]))
      if row["contact_s"]:
        self.assertEqual(row["contact_s"], row["end_s"])
        self.assertEqual((row["min_gap_m"], row["final_gap_m"], row["terminal_stop"]), ("0.0", "0.0", "False"))
        self.assertGreater(float(row["impact_kph"]), 0.)
      else:
        self.assertFalse(row["impact_kph"])
        self.assertEqual(row["end_s"], "27.99" if "cutoff_s" in row else "21.99")
      if row["stop_s"]:
        self.assertLess(float(row["stop_s"]), 10.)
        self.assertAlmostEqual(float(row["stop_gap_m"])+float(row["lead_m"])-float(row["move_m"]),
                               float(row["final_gap_m"]), delta=1.6e-5)
      if row["launch_s"]:
        self.assertLess(float(row["stop_s"]), float(row["positive_s"]))
        self.assertLess(float(row["positive_s"]), float(row["launch_s"]))
        self.assertGreater(float(row["move_m"]), 0.)
        if row["restop_s"]:
          self.assertGreater(float(row["restop_s"]), float(row["launch_s"]))
      if row["coast_s"]:
        self.assertLessEqual(float(row["coast_s"]), float(row["pcm_off_s"]))
        self.assertGreaterEqual(float(row["coast_m"]), 0.)

  def test_types_only_diverge_with_the_lockout_status(self):
    for plant, case in product(experiment.PLANTS, experiment.cases()):
      a, b = (self.rows[plant, kind, case.name] for kind in (1, 2))
      if case.signal == "flag":
        self.assertEqual(a["fault_s"], a["acc_fault_s"])
        self.assertEqual(a["fault_s"], a["disable_s"])
        self.assertEqual(a["cancel_frames"], "1")
        self.assertEqual(a["cancel_s"], a["coast_s"])
        self.assertAlmostEqual(float(a["pcm_off_s"])-float(a["coast_s"]), .01)
        self.assertLessEqual(float(a["cancel_s"])-float(a["fault_s"]), .020001)
        self.assertFalse(b["acc_fault_s"] or b["cancel_s"] or b["disable_s"] or b["coast_s"])
        base = self.rows[plant, 2, "roll8" if case.distance else "still"]
        for key in ("stop_s", "launch_s", "restop_s", "move_m", "final_gap_m"):
          self.assertEqual(b[key], base[key])
      else:
        for key in a.keys()-{"acc_type"}:
          self.assertEqual(a[key], b[key], (plant, case.name, key))
      if case.signal == "off":
        self.assertEqual(a["fault_s"], a["disable_s"])
        self.assertEqual(a["fault_s"], a["pcm_off_s"])
        self.assertFalse(a["cancel_s"] or a["acc_fault_s"])

  def test_following_and_stop_vs_parked_exit(self):
    for plant, kind in product(experiment.PLANTS, (1, 2)):
      wait, roll, go, parked = (self.rows[plant, kind, name] for name in ("still", "roll1", "roll8", "parked_off"))
      for row in (wait, roll, go, parked):
        self.assertEqual((row["stop_s"], row["stop_gap_m"]), (wait["stop_s"], wait["stop_gap_m"]))
        self.assertEqual(row["terminal_stop"], "True")
      self.assertEqual((wait["move_m"], roll["move_m"], parked["move_m"]), ("0.0",)*3)
      self.assertTrue(go["launch_s"] and go["restop_s"])
      self.assertGreater(float(go["move_m"]), 0.)
      self.assertFalse(parked["launch_s"])
      self.assertEqual(parked["coast_s"], "10.0")

  def test_lead_dropout_and_reacquisition(self):
    for plant, kind in product(experiment.PLANTS, (1, 2)):
      for name in ("vision", "radar"):
        row = self.rows[plant, kind, name]
        self.assertFalse(row["disable_s"] or row["contact_s"] or row["launch_s"])
      for ticks in (150, 250, 350):
        row = self.rows[plant, kind, f"both{ticks}"]
        self.assertEqual((row["fault_s"], row["loss_s"]), ("10.0", "10.15"))
        self.assertFalse(row["disable_s"])
        self.assertTrue(row["launch_s"])
        if row["back_s"]:
          self.assertEqual(float(row["back_s"]), 10.+ticks/100.)
        self.assertAlmostEqual(float(row["at_fault_gap_m"]), float(row["stop_gap_m"]))
        self.assertEqual(row["at_fault_kph"], "0.0")
    example = self.rows["nominal", 1, "both250"]
    self.assertEqual((example["launch_s"], example["back_s"], example["brake_s"]), ("11.07", "12.5", "12.96"))
    self.assertAlmostEqual(float(example["impact_kph"]), 6.96966)

  def test_no_moving_endpoint_is_mislabeled_as_safe(self):
    expected = {k for k, r in self.rows.items() if not r["contact_s"] and r["terminal_stop"] != "True"}
    self.assertEqual(set(self.tail), expected)
    self.assertIn(("nominal", 1, "restart_off"), expected)
    for key, row in self.tail.items():
      old = self.rows[key]
      self.assertEqual(row["cutoff_s"], old["end_s"])
      self.assertEqual(row["cutoff_gap_m"], old["final_gap_m"])
      self.assertGreater(float(row["cutoff_kph"]), 0.)
      self.assertGreater(float(row["end_s"]), float(old["end_s"]))
      for col in ("stop_s", "launch_s", "coast_s", "disable_s"):
        self.assertEqual(row[col], old[col])
      self.assertTrue(row["contact_s"] or row["terminal_stop"] == "True")

  def test_late_contact_is_counted_once(self):
    final = self.rows | self.tail
    self.assertEqual((len(self.tail), len(final)), (5, 56))
    self.assertEqual(sum(bool(r["contact_s"]) for r in self.rows.values()), 15)
    self.assertEqual(sum(bool(r["contact_s"]) for r in final.values()), 17)
    for kind in (1, 2):
      normal = self.tail["nominal", kind, "restart_off"]
      self.assertEqual((normal["cutoff_gap_m"], normal["contact_s"], normal["impact_kph"]), ("0.03501", "22.19673", "0.52776"))
      slow = self.tail["slow", kind, "restart_off"]
      self.assertEqual((slow["restop_s"], slow["final_gap_m"]), ("22.95", "0.24636"))
