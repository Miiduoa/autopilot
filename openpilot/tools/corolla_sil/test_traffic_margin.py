"""Offline stopping-distance arithmetic, causal receipt, stress and US-101 evidence."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_margin as model
from openpilot.tools.corolla_sil import traffic_margin_stress as stress
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestMargin(unittest.TestCase):
  def test_discrete_stop(self):
    for speed in (0., .15, 1.4, 12., 20.):
      for accel in (-3., -.25, 0., 1.2):
        for first in (-3., 0., 1.2):
          s, v, a = gap.advance(0., speed, accel, first)
          for _ in range(150):
            s, v, a = gap.advance(s, v, a, -gap.BRAKE)
          self.assertAlmostEqual(s, model.stopping(0., speed, accel, first))
          self.assertEqual(v, 0.)

  def test_cap_and_infeasible(self):
    pending = [0., .25, .5]
    state = model.coast_queue(12., 0., pending)
    best = model.stopping(*state, -3.)
    worst = model.stopping(*state, 1.2)
    self.assertGreater(worst, best)
    mid = (best+worst)*.5
    desired, _ = model.choose(12., 0., pending, 1.2, mid+model.BUFFER)
    self.assertLessEqual(model.stopping(*state, desired), mid)
    self.assertGreater(model.stopping(*state, desired+.005), mid)
    self.assertEqual(model.choose(12., 0., pending, 1.2, best+1.)[0], -3.)
    self.assertEqual(model.choose(12., 0., pending, 1.2, worst+3.)[0], 1.2)
    self.assertEqual(model.choose(12., 0., pending, 1.2, np.inf)[0], 1.2)

  def test_lead_bound_undoes_age(self):
    for age in (0, 3, 6):
      scene = stress.Scene(34, 8, 2.75, 1.4, age)
      args = stress.synthetic(scene)
      trial = model.drive(args, "queue").trial
      j = 32+age
      frame, old = args[0][j], args[0][j-1]
      g = trial.gaps[j]
      lead = model.leader(frame, old, g, trial.y[j])
      # Two consecutive captures wholly inside the -8 m/s² interval.
      expected = 200.+34.+15.*2.25+15.**2/16.-trial.y[j]
      self.assertAlmostEqual(lead.endpoint, expected)
      self.assertTrue(lead.slowing)
      self.assertLess(model.leader(frame, replace(old, ids=old.ids+10), g, trial.y[j]).endpoint, expected)

  def test_causal_and_bounded(self):
    scene = stress.Scene(34, 8, 2.75, 0., 3)
    first = stress.synthetic(scene)
    later = stress.synthetic(replace(scene, onset=4.25))
    for mode in model.MODES:
      a, b = (model.drive(args, mode).trial for args in (first, later))
      # First faster slowdown after 22.5 ticks is sampled at tick 23, received at 26.
      np.testing.assert_array_equal(a.demand[:26], b.demand[:26])
      np.testing.assert_array_equal(a.y[:30], b.y[:30])
      self.assertGreater(np.max(np.abs(a.y-b.y)), .01)
      self.assertGreaterEqual(np.min(a.demand), -3.)
      self.assertLessEqual(np.max(a.demand), 1.2)
      self.assertGreaterEqual(np.min(a.speed), 0.)
      moving = a.speed[2:] > 0.
      self.assertTrue(np.all(np.abs(np.diff(a.acceleration[:-1]))[moving] <= .25+1e-10))
    with self.assertRaises(ValueError):
      model.drive(first, "queue", estimate=0)

  def test_tangency_and_initial_overlap(self):
    self.assertAlmostEqual(stress.root(.00125, -.05, 1., .1), .05, places=7)
    self.assertIsNone(stress.root(.00126, -.05, 1., .1))
    self.assertEqual(stress.root(0., .5, 1., .1), 0.)
    self.assertAlmostEqual(stress.root(.04, -.5, 0., .1), .08)


class TestMarginEvidence(unittest.TestCase):
  def test_recorded_grid(self):
    original = {(r["case"], r["clock"]): r for r in read("traffic_escape_cases")}
    cases = read("traffic_margin_cases")
    self.assertEqual(len(cases), 311)
    self.assertEqual(set(original), {(r["case"], r["clock"]) for r in cases})
    summary = read("traffic_margin")
    self.assertEqual(len(summary), 60)
    for r in summary:
      totals = Counter()
      for item in cases:
        if item["kind"] != r["kind"][0] or (r["group"] == "protected" and item["protected"] == "0"):
          continue
        old = original[item["case"], item["clock"]]
        self.assertEqual(item["protected"], old["protected"])
        merged = old | item
        if r["scope"] == "inner9" and any(merged[m[:2]+"9_edge"] == "1" for m in model.MODES):
          continue
        key = r["mode"][:2]+r["scope"][-1]
        contact = "@" in merged[key]
        paired = bool(merged[key+"_pair"])
        totals.update(requests=1, contact=int(contact), added_pair=int(paired), union=int(contact or paired),
                      edge=int(merged[key+"_edge"]), orig=int("@" in merged[key+"_ref"]))
      for field, count in totals.items():
        self.assertEqual(int(r[field]), count, (field, r))
      self.assertEqual(int(r["contact"]), sum(int(r[f]) for f in ("nose", "tail", "side")))

  def test_synthetic_grid(self):
    trials = read("traffic_margin_trials")
    keys = ("family", "room", "lead", "onset", "rear_lag", "age", "lag", "estimate")
    self.assertEqual(len(trials), 424)
    self.assertEqual(len({tuple(r[k] for k in keys) for r in trials}), len(trials))
    rows = read("traffic_margin_stress")
    for r in rows:
      selected = [s for s in trials if all(s[k] == r[k] for k in ("family", "lag", "estimate"))
                  and (r["age"] == "all" or r["age"] == s["age"])]
      self.assertEqual(len(selected), int(r["requests"]))
      for key, ending in (("head", "n"), ("tail", "t"), ("clear", "O")):
        self.assertEqual(int(r[key]), sum(s[r["mode"]].endswith(ending) for s in selected))
      self.assertEqual(int(r["new"]), sum(s["fixed"] == "O" and s[r["mode"]] != "O" for s in selected))
      if r["mode"] not in model.BASE:
        self.assertEqual(int(r["tight"]), sum(bool(s[r["mode"]+"_tight"]) for s in selected))
        self.assertEqual(int(r["unsettled"]), sum(r["mode"] in s["moving"].split("|") for s in selected))

  def test_censored_neighbor_events(self):
    cases = {(r["case"], r["clock"]): r for r in read("traffic_margin_cases")}
    self.assertEqual(cases["26", "f"]["qu9"], "144@3.73775t")
    self.assertEqual(cases["26", "f"]["wa9_pair"], "144-145@9.49652")
    selected = read("traffic_margin_detail")
    for row in selected:
      if row["case"].isdigit():
        original = cases[row["case"], row["timing"][0]]
        k = row["mode"][:2]
        self.assertEqual((original[k+"9"], original[k+"9_pair"], original[k+"_s"]),
                         (row["ego"], row["pairs"], row["first_cap_s"]))
      if row["case"] == "444":
        self.assertLess(float(row["first_out_s"]), float(row["ego"].split("@")[1][:-1]))
      if row["case"].startswith("gap34"):
        self.assertEqual((row["first_cap_s"], row["ego"]), ("2.2", "O"))

  def test_missed_delay_and_incompatible_spacing(self):
    trials = read("traffic_margin_trials")
    same = {int(r["estimate"]): r for r in trials if r["family"] == "offset" and r["room"] == "34"
            and r["onset"] == "4.25" and r["rear_lag"] == "0.0" and r["lag"] == "6" and r["age"] == "0"}
    self.assertEqual(same[3]["queue"], "2@9.48516n")
    self.assertEqual(same[6]["queue"], "O")
    for m in model.BASE:
      self.assertEqual(same[3][m], same[6][m])
    trapped = [r for r in trials if r["family"] == "offset" and r["room"] == "16"
               and r["onset"] == "1.65" and r["rear_lag"] == "2.4"]
    self.assertEqual(len(trapped), 9)
    front, rear = stress.Scene(16, 8, 1.65, 2.4, 0).actors()
    self.assertAlmostEqual(32.+stress.distance(19., *front)-stress.distance(19., *rear), -.3875)
    self.assertTrue(all(r[m] != "O" for r in trapped for m in model.MODES))
