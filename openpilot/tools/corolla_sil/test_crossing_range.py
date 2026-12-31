"""Causal camera visibility, absolute controller clocks and matched stationary contact scoring."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_range as cr, crossing_range_study as study, crossing_rays as rays
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestApproach(unittest.TestCase):
  def test_grid_and_settings(self):
    cases = list(cr.grid())
    self.assertEqual((len(cases), len(set(cases))), (48, 48))
    for key, value in (("pre", 1), ("delay", 0), ("delay", 9), ("delay", 2.), ("source", "unknown"), ("plant", "other"), ("gap", 0)):
      with self.assertRaises(ValueError):
        replace(cases[0], **{key: value})

  def test_cruise_prefix(self):
    observer = cr.Approach(cr.Case("slow", cr.PRE, 18, "ideal", 2))
    for i in range(60):
      self.assertEqual(observer.at(i, i*.4), ())
    self.assertFalse(observer.frames)
    for i in range(60, 65):
      self.assertEqual(observer.at(i, i*.4), () if i < 64 else (42.,))
    self.assertEqual(observer.on, [False, False, True])
    with self.assertRaises(ValueError):
      observer.at(64, 27.)
    with self.assertRaises(ValueError):
      observer.at(65, -1.)

  def test_visibility_boundary(self):
    camera = cr.Approach(cr.Case("nominal", 0, 24, "rays", 2))
    for i in range(9):
      observed = camera.at(i, [0., 4.9999, 5.0001, 6., 7.][i//2])
      self.assertEqual(observed, (24.,) if i == 8 else ())
    self.assertEqual([f.warning for f in camera.frames], [False, False, True, True, True])
    self.assertEqual(camera.on, [False, False, False, False, True])
    ideal = cr.Approach(cr.Case("nominal", 0, 24, "ideal", 0))
    self.assertEqual(ideal.at(0, 0.), (24.,))

  def test_translation_and_contact(self):
    t = cr.Case("nominal", cr.PRE, 18, "rays", 2)
    time = np.arange(1801)/100.
    speed = np.full(len(time), 8.)
    r = cr.replay.Result("toy", time, {"x": 8.*time, "v_true": speed, "a_true": speed*0.}, [""]*len(time), False,
                         0., 0., None, 0., 0., 0, [], False, 0, 0)
    local = study.window(t, r)
    self.assertEqual((len(local.t), local.t[-1], local.cols["x"][0]), (1501, 15., 0.))
    self.assertEqual(r.cols["x"][300], 24.)
    score = study.scoring(t, local)
    self.assertAlmostEqual(score["contact_s"], 2.25)
    self.assertAlmostEqual(score["impact_kph"], 28.8)
    with self.assertRaises(ValueError):
      study.window(t, SimpleNamespace(t=time[:-1]))

  def test_initial_view_and_missing_event(self):
    case = cr.Case("nominal", 0, 18, "rays", 2)
    observer = cr.Approach(case)
    observer.at(0, 0.)
    self.assertEqual(observer.frames, [rays.Camera().observe(rays.world("stay", 30).frames[0], 0.)])
    with self.assertRaises(ValueError):
      study.at([False, False])


class TestRangeEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("crossing_range")
    cls.table = {cr.Case(row["plant"], int(float(row["lead_in_s"])*10), int(row["gap_m"]),
                         row["source"], int(float(row["delay_s"])*10)): row for row in cls.rows}

  def test_design_and_safety(self):
    self.assertEqual(len(self.rows), 48)
    self.assertEqual(set(self.table), set(cr.grid()))
    for case, row in self.table.items():
      self.assertLess(abs(float(row["entry_kph"])-30.), .002)
      self.assertEqual([row[f] for f in ("blocked", "can_invalid", "rx_invalid")], ["0"]*3)
      self.assertAlmostEqual(float(row["enabled_s"]), .51-case.pre/10.)
      self.assertAlmostEqual(float(row["wait_s"]), float(row["seen_s"])+case.delay/10.)
      stages = [float(row[name]) for name in ("wait_s", "target_s", "plan_s", "control_s", "pcm_s", "decel_s", "end_s")]
      self.assertEqual(stages, sorted(stages))
      self.assertAlmostEqual(float(row["advanced_m"])+float(row["min_m"]), case.gap, delta=.000011)
      self.assertEqual(bool(row["rays"]), case.source == "rays")
      if row["contact_s"]:
        self.assertEqual(row["min_m"], "0.0")
        self.assertGreater(float(row["short_floor_m"]), 0.)
        self.assertFalse(row["terminal_stop"])
      else:
        self.assertEqual(row["terminal_stop"], "True")
        self.assertFalse(row["short_floor_m"])
        self.assertGreater(float(row["min_m"]), 0.)

  def test_frozen_approach(self):
    prior = [r for r in read("crossing_rays") if (r["kph"], r["scene"], r["rule"]) == ("30", "stay", "wide")]
    self.assertEqual(len(prior), 2)
    for row in prior:
      now = self.table[cr.Case("nominal", 0, 18, "rays", int(row["delay"]))]
      for field in ("contact_s", "impact_kph", "advanced_m", "min_m"):
        self.assertEqual(now[field], row[field])
      self.assertEqual([now[k] for k in ("plan_s", "onset_s", "pcm_s", "decel_s")], ["0.51", "0.51", "0.63", "0.79"])

  def test_initial_engagement_and_instant_cue(self):
    for vehicle in cr.replay.PLANTS:
      cold = self.table[cr.Case(vehicle, 0, 18, "ideal", 0)]
      warm = self.table[cr.Case(vehicle, cr.PRE, 18, "ideal", 0)]
      self.assertEqual((cold["pcm_s"], warm["pcm_s"]), ("0.63", "0.12"))
      self.assertEqual(bool(warm["contact_s"]), vehicle == "slow")
      for delay in (2, 5):
        row = self.table[cr.Case(vehicle, 0, 18, "rays", delay)]
        for field in ("control_s", "pcm_s", "decel_s", "contact_s", "impact_kph"):
          self.assertEqual(cold[field], row[field])

  def test_sampled_intervals(self):
    for vehicle, delay, first in (("nominal", 2, 19), ("nominal", 5, 21), ("slow", 2, 21), ("slow", 5, 24)):
      for gap in cr.GAPS:
        row = self.table[cr.Case(vehicle, cr.PRE, gap, "ideal", delay)]
        self.assertEqual(bool(row["contact_s"]), gap < first)
        if gap < first:
          cap = 3.5*cr.replay.PLANTS[vehicle].gain
          bound = (float(row["impact_kph"])/3.6)**2/(2*cap)
          self.assertAlmostEqual(bound, float(row["short_floor_m"]), delta=.00001)

  def test_submillimetre_sampling_boundary(self):
    a, b = (self.table[cr.Case(v, cr.PRE, 24, "rays", 2)] for v in ("nominal", "slow"))
    self.assertEqual((a["seen_s"], b["seen_s"]), ("0.7", "0.6"))
    self.assertLess(float(a["previous_gap_m"])-float(b["seen_gap_m"]), .001)
    self.assertAlmostEqual(float(a["min_m"]), .13165)

  def test_same_input_and_late_visibility(self):
    for vehicle, delay in product(cr.replay.PLANTS, (2, 5)):
      t = cr.Case(vehicle, cr.PRE, 18, "rays", delay)
      camera, ideal = self.table[t], self.table[replace(t, source="ideal")]
      self.assertEqual(camera["contact_s"], ideal["contact_s"])
      self.assertEqual(camera["impact_kph"], ideal["impact_kph"])
      self.assertTrue(camera["contact_s"])
      camera, ideal = (self.table[replace(t, gap=24, source=name)] for name in ("rays", "ideal"))
      self.assertGreater(float(camera["previous_gap_m"]), 19.)
      self.assertLessEqual(float(camera["seen_gap_m"]), 19.)
      self.assertGreaterEqual(int(camera["rays"]), 3)
      self.assertFalse(ideal["contact_s"])
      self.assertGreater(float(ideal["min_m"]), float(camera["min_m"]))
      self.assertEqual(bool(camera["contact_s"]), (vehicle, delay) != ("nominal", 2))

  def test_event_series(self):
    rows = read("crossing_range_event")
    self.assertEqual(len(rows), 404)
    for pre, delay in product((0, cr.PRE), (2, 5)):
      batch = [r for r in rows if float(r["lead_in_s"]) == pre/10. and float(r["delay_s"]) == delay/10.]
      self.assertEqual([round(float(r["time_s"])*100) for r in batch], list(range(101)))
      for i, row in enumerate(batch):
        self.assertEqual((row["wait"], row["enabled"], row["sent"]), (str(i >= delay*10), str(i+pre*10 >= 51), str(i % 3 == 0)))
        if i % 3:
          self.assertEqual(row["received"], batch[i-1]["received"])
      ref = self.table[cr.Case("nominal", pre, 18, "rays", delay)]
      self.assertEqual(next(row["time_s"] for row in batch if row["sent"] == row["permit"] == "True" and
                            float(row["received"]) <= -.5), ref["pcm_s"])
      self.assertEqual(next(row["time_s"] for row in batch if float(row["motion"]) <= -.5), ref["decel_s"])
