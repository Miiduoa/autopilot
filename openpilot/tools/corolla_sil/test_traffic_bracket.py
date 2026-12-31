"""Causal lag hypotheses, paired replay, and independent checks of the synthetic evidence."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import traffic_bracket as model
from openpilot.tools.corolla_sil import traffic_bracket_replay as replay
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_margin as margin
from openpilot.tools.corolla_sil import traffic_margin_stress as stress
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestBracket(unittest.TestCase):
  def test_only_observed_response(self):
    cmd = np.zeros(8)
    self.assertEqual(model.plausible(model.LAGS, 7, 12., 0., 0., cmd), model.LAGS)
    cmd[4] = 1.2
    self.assertEqual(model.plausible(model.LAGS, 7, 12., 0., .25, cmd), (3,))
    self.assertEqual(model.plausible(model.LAGS, 7, 12., 0., 0., cmd), (4, 5, 6))
    self.assertEqual(model.plausible(model.LAGS, 7, 12., 0., -.25, cmd), ())
    # Different requests can imply the same acceleration after slew limiting.
    cmd[1:5] = [.7, .8, .9, 1.]
    self.assertEqual(model.plausible(model.LAGS, 7, 12., 0., .25, cmd), model.LAGS)

  def test_fallback_and_worst_front_bound(self):
    pending = np.array([.25, .5, .75, .5, 0., -.25])
    g = gap.Neighbors(25., -.3)
    lead = margin.Lead(39., False)
    d = model.decide("range", model.LAGS, 12., .25, pending, 1.2, 0., lead, g)
    for mode in ("infer", "pair"):
      self.assertEqual(d, model.decide(mode, (), 12., .25, pending, 1.2, 0., lead, g))
    for lag in model.LAGS:
      cap, best = margin.choose(12., .25, pending[-lag:], 1.2, lead.endpoint)
      self.assertLessEqual(d.spare, best+1e-9)
      self.assertLessEqual(d.value, cap+.005)

  def test_rear_respects_danger_cue(self):
    g = gap.Neighbors(19., -3., 5., 2.)
    lead = margin.Lead(10., False)
    pending = np.zeros(10)

    def pick(vehicle, estimate):
      return model.decide("pair", model.LAGS, 12., 0., pending, 1.2, 0., estimate, vehicle)

    self.assertTrue(pick(g, lead).opposed)
    self.assertEqual(pick(g, lead).value, 0.)
    self.assertEqual(pick(g, replace(lead, slowing=True)).value, -3.)
    self.assertEqual(pick(replace(g, closing=1.), lead).value, -3.)
    self.assertEqual(pick(replace(g, rear=100.), lead).value, -3.)
    self.assertLessEqual(model.rear_room(g, 12., 0., pending, -3., model.LAGS),
                         model.rear_room(g, 12., 0., pending, -3., (6,)))

  def test_no_future_sensor_or_plant(self):
    s = stress.Scene(34, 8, 2.75, 0., 3)
    early = stress.synthetic(s)
    late = stress.synthetic(replace(s, onset=4.25))
    for mode in model.MODES:
      a, b = (model.drive(args, mode, 3) for args in (early, late))
      # At 2.75 s, the first changed sample is received on tick 26 from the request.
      np.testing.assert_array_equal(a.trial.demand[:26], b.trial.demand[:26])
      np.testing.assert_array_equal(a.trial.y[:30], b.trial.y[:30])
      slow = model.drive(early, mode, 6)
      # Through the first nonzero request and actuator queue the controller has identical evidence.
      np.testing.assert_array_equal(a.trial.demand[:14], slow.trial.demand[:14])
      np.testing.assert_array_equal(a.counts[:14], slow.counts[:14])
      self.assertTrue(np.all((a.trial.demand >= -3.) & (a.trial.demand <= 1.2)))
      self.assertTrue(np.all(a.trial.speed >= 0.))
      self.assertTrue(np.all(np.abs(np.diff(a.trial.acceleration[:-1]))[a.trial.speed[2:] > 0.] <= .25+1e-10))
    trial = model.drive(early, "pair", 3)
    self.assertTrue(replay.denied(early, early[0], trial.trial))
    broken = list(early[0])
    broken[18] = replace(broken[18], capture=19)
    with self.assertRaises(ValueError):
      model.drive((broken, *early[1:]), "infer", 3)

  def test_unannounced_switch(self):
    index = [model.applied_index(j, 3, (20, 6)) for j in range(17, 27)]
    self.assertEqual(index, [14, 15, 16, 16, 16, 16, 17, 18, 19, 20])
    self.assertEqual(model.applied_index(20, 6, (20, 3)), 17)
    args = stress.synthetic(stress.Scene(34, 8, 2.75, 0., 3))
    old = model.drive(args, "pair", 3)
    new = model.drive(args, "pair", 3, switch=(20, 6))
    np.testing.assert_array_equal(new.trial.y[:21], old.trial.y[:21])
    np.testing.assert_array_equal(new.trial.demand[:21], old.trial.demand[:21])
    np.testing.assert_array_equal(new.counts[:21], old.counts[:21])

  def test_out_of_support(self):
    args = stress.synthetic(stress.Scene(34, 8, 4.25, 0., 3))
    for lag in model.LAGS:
      trial = model.drive(args, "infer", lag)
      self.assertIn(lag, trial.selected)
      self.assertFalse(np.any(trial.counts == 0))
    trial = model.drive(args, "infer", 8)
    self.assertEqual((trial.selected[16], trial.counts[17]), (6, 0))
    self.assertFalse(trial.counts[17:].any())


class TestBracketEvidence(unittest.TestCase):
  def test_prior_scripts(self):
    trials = read("traffic_bracket_trials")
    previous = {(r["family"], r["room"], r["lead"], r["onset"], r["rear_lag"], r["age"], r["lag"]): r
                for r in read("traffic_margin_trials") if r["estimate"] == "3"}
    self.assertEqual(len(trials), 424)
    for r in trials:
      if r["lag"] in ("3", "6"):
        self.assertEqual(r["watch"], previous[tuple(r[k] for k in ("family", "room", "lead", "onset", "rear_lag", "age", "lag"))]["watch"])
    for r in read("traffic_bracket_stress"):
      selected = [t for t in trials if t["family"] == r["family"] and t["lag"] == r["lag"] and r["age"] in ("all", t["age"])]
      mode = r["mode"]
      self.assertEqual(len(selected), int(r["requests"]))
      self.assertEqual(sum(t[mode].endswith("n") for t in selected), int(r["front"]))
      self.assertEqual(sum(t[mode].endswith("t") for t in selected), int(r["rear"]))
      self.assertEqual(sum(t["watch"] == "O" and t[mode] != "O" for t in selected), int(r["added"]))
      self.assertEqual(sum(t["watch"] != "O" and t[mode] == "O" for t in selected), int(r["removed"]))
      self.assertEqual(sum(mode in t["moving"].split("|") for t in selected), int(r["unsettled"]))
      if mode in ("infer", "pair"):
        self.assertEqual(sum(t["lag"] in t[mode+"_lag"].split("|") for t in selected), int(r["identified"]))

  def test_real_denominators(self):
    original = {(r["case"], r["clock"]): r for r in read("traffic_margin_cases") if r["protected"] == "1"}
    cases = read("traffic_bracket_cases")
    self.assertEqual(len(cases), 208)
    self.assertEqual({(r["case"], r["clock"], r["lag"]) for r in cases}, {(*k, lag) for k in original for lag in ("3", "6")})
    for row in cases:
      if row["lag"] == "3":
        prior = original[row["case"], row["clock"]]
        for tick in ("6", "9"):
          for suffix in ("", "_ref", "_pair"):
            self.assertEqual(row["w"+tick+suffix], prior["wa"+tick+suffix])
      if row["changed_s"]:
        self.assertGreaterEqual(float(row["changed_s"])-float(row["rear_s"]), .1*int(row["lag"])-1e-9)
    for r in read("traffic_bracket"):
      counts = Counter()
      for row in cases:
        if row["held"] == "0" or row["lag"] != r["lag"] or row["kind"] != r["kind"][0]:
          continue
        if r["scope"] == "inner9" and any(int(row[k+"9_edge"]) for k in "wrip"):
          continue
        key = r["mode"][0]+r["scope"][-1]
        contact, pair = "@" in row[key], bool(row[key+"_pair"])
        counts.update(requests=1, orig=int("@" in row[key+"_ref"]), contact=int(contact), added_pair=int(pair), union=int(contact or pair))
      for k, v in counts.items():
        self.assertEqual(v, int(r[k]))

  def test_changed_latency_grid(self):
    rows = read("traffic_bracket_switch")
    self.assertEqual(len(rows), 32)
    self.assertEqual({(r["start"], r["end"]) for r in rows}, {("3", "6"), ("6", "3")})
    for r in rows:
      for mode in ("infer", "pair"):
        self.assertIn(r[mode+"_at_change"], ("0", r["start"]))
        if r[mode+"_fallback"]:
          self.assertGreater(float(r[mode+"_fallback"]), float(r["switch_s"]))

  def test_changed_latency_pair_against_recorded_evidence(self):
    scene = stress.Scene(16, 8, 2.75, 0., 3)
    args = stress.synthetic(scene)
    recorded = [r for r in read("traffic_bracket_switch") if r["room"] == "16" and r["rear_lag"] == "0.0"]
    self.assertEqual(len(recorded), 4)
    for r in recorded:
      tick = round(10*float(r["switch_s"]))-5
      for mode in ("infer", "range"):
        item = model.drive(args, mode, int(r["start"]), switch=(tick, int(r["end"])))
        code, _ = stress.outcome(item, scene)
        self.assertEqual(r[mode], code)
        if mode == "infer":
          self.assertEqual(str(item.selected[tick]), r["infer_at_change"])
          fallback = np.flatnonzero(item.counts == 0)
          self.assertEqual((int(fallback[0])+5)/10., float(r["infer_fallback"]))

  def test_adjacent_plant_lags_against_recorded_evidence(self):
    scene = stress.Scene(34, 8, 4.25, 0., 3)
    args = stress.synthetic(scene)
    recorded = [r for r in read("traffic_bracket_trials")
                if r["family"] == "offset" and r["room"] == "34" and r["onset"] == "4.25" and r["age"] == "3" and r["rear_lag"] == "0.0"]
    self.assertEqual(sorted(int(r["lag"]) for r in recorded), [3, 4, 5, 6, 8])
    for r in recorded:
      item = model.drive(args, "pair", int(r["lag"]))
      code, _ = stress.outcome(item, scene)
      self.assertEqual(code, r["pair"])
