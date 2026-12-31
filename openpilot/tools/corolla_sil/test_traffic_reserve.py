"""Causality, signed gaps, queue preservation and paired US-101 evidence."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import traffic
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_reserve as policy
from openpilot.tools.corolla_sil import traffic_reserve_replay as study
from openpilot.tools.corolla_sil import traffic_response as model
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read
from openpilot.tools.corolla_sil.test_traffic_response import inputs, scene


def convoy(rear=12., third=5., closing=0., front=100., timing="fresh"):
  data = scene()
  ego, lead, *followers = data.reshape(-1, 81, 18)
  lead[:, 5] = ego[:, 5]+front/traffic.FT
  offset = -traffic.LENGTH-rear+closing*(ego[:, 1]-15.)*.1
  for i, rows in enumerate(followers):
    rows[:, 4] = gap.SPACING*1.5/traffic.FT
    rows[:, 5] = ego[:, 5]+(offset-i*(4.5+third))/traffic.FT
    rows[:, 13] = 2.
  return inputs(data, timing)


class TestReserve(unittest.TestCase):
  def test_third_and_source(self):
    for timing in ("fresh", "delay", "burst"):
      args, _, _ = convoy(timing=timing)
      s = policy.start(args)
      self.assertEqual((s.follower, s.behind), (3, 4))
      self.assertAlmostEqual(s.rear, 1.)
      self.assertAlmostEqual(s.third, -1.4)
      self.assertAlmostEqual(s.source, 92.5)
      self.assertEqual(s.plans(), {"base": "now", "rear": "now", "third": "stay", "retry": "wait", "protected": "wait",
                                   "broad": "wide"})
    self.assertEqual(policy.start(convoy(front=7.)[0]).plans()["protected"], "now")
    self.assertFalse(policy.start(convoy(third=7.)[0]).veto)
    self.assertFalse(policy.start(convoy(rear=30.)[0]).veto)
    self.assertFalse(policy.start(inputs(scene())[0]).veto)

  def test_causal_projection(self):
    for timing in ("fresh", "delay", "burst"):
      args, _, _ = convoy(rear=14., third=20., closing=2., timing=timing)
      s = policy.start(args)
      self.assertAlmostEqual(s.rear, 14.-6.-2.-.45*22.)
      obs = args[0][0]
      hidden = replace(obs, known=np.zeros_like(obs.known), vy=np.full_like(obs.vy, 123.))
      self.assertAlmostEqual(policy.start(((hidden,), *args[1:])).rear, 14.+2.*obs.age-2.-.45*20.)
      self.assertEqual(policy.start(((obs,), *args[1:])), s)

  def test_retry_preserves_queued_commands(self):
    args, _, _ = convoy(rear=9., third=20., closing=-3., front=19.5)
    self.assertTrue(policy.start(args).veto)
    trial, tick = policy.drive(args, "wait")
    stay, _ = policy.drive(args, "stay")
    self.assertEqual(tick, 10)
    self.assertTrue(np.any(stay.acceleration[:10]))
    model.verify_prefix(trial, stay, 10, 3)
    self.assertNotEqual(trial.lateral.ax[10], stay.lateral.ax[10])
    fresh = args[0]
    blocked = replace(fresh[10], y=fresh[10].y+np.array([0., 8., 8.]))
    stopped, tick = policy.drive(((*fresh[:10], blocked, *fresh[11:]), *args[1:]), "wait")
    self.assertIsNone(tick)
    np.testing.assert_array_equal(stopped.lateral.x, stay.lateral.x)
    with self.assertRaises(ValueError):
      policy.drive(args, "unlimited")

  def test_original_matches_direct_response(self):
    for timing in ("fresh", "delay", "burst"):
      args, world, original = inputs(scene(), timing)
      _, direct, _ = model.solve(args, world, original, "guard", 3, chain=False)
      base, result, tick = policy.solve(args, world, "now")
      self.assertEqual(tick, 0)
      np.testing.assert_array_equal(base.y, original.y)
      np.testing.assert_array_equal(result.trial.y, direct.trial.y)
      self.assertEqual(result.alarms, direct.alarms)
      self.assertEqual(result.actions, direct.actions)
      self.assertTrue(result.actions)
      snapshot = study.assess(args, world, "stay")
      self.assertFalse(snapshot.followers)
      self.assertFalse(snapshot.crossed)
      self.assertTrue(snapshot.out.extra)

  def test_broader_envelope_without_lane_label(self):
    args, _, _ = convoy()
    frame = args[0][0]
    x = frame.x.copy()
    x[2] += gap.SPACING
    view = replace(frame, x=x, lane=np.array([False, True, False]))
    s = policy.start(((view,), *args[1:]))
    self.assertFalse(s.veto)
    self.assertTrue(s.wide_veto)
    self.assertEqual((s.actor, s.behind), (4, None))
    self.assertAlmostEqual(s.wide, -1.4)
    self.assertEqual(s.plans()["broad"], "wide")

  def test_suppressed_reaction(self):
    args, world, base = inputs(scene())
    _, normal, _ = policy.solve(args, world, "now")
    self.assertEqual(set(normal.actions), {3})
    _, no_pulse, _ = policy.solve(args, world, "now", exclude=3)
    self.assertEqual(no_pulse.actions, {})
    np.testing.assert_array_equal(no_pulse.trial.y, base.y)
    np.testing.assert_array_equal(no_pulse.world.y, world.y)
    model.verify_prefix(normal.trial, no_pulse.trial, normal.receipt, 3)


def classification(row, mode):
  space = policy.Space(float(row["rear"] or "inf"), float(row["third"] or "inf"),
                       float(row["source"] or "inf"), wide=float(row["wide_m"] or "inf"))
  action = space.plans()[mode]
  text = row[action]
  if not text:
    raise ValueError("Missing selected trial")
  paired = bool(row[action+"_pair"])
  contact = "@" in text
  conflict = paired or contact
  now = action == "now"
  delayed = row.get(action+"_retry") == "1"
  pulse = bool(row[action+"_pulse"])
  ids = row[action+"_pulse"].split("|")
  entering = row[action+"_cross"] == "1" and row["initial"] == "0"
  denied = row.get(action+"_deny", "")
  if denied and (conflict or not entering or any(v.split("@")[0] not in ids for v in denied.split("|"))):
    raise ValueError("Invalid suppression comparison")
  return Counter(requests=1, now=int(now), delayed=int(delayed), held=int(not now and not delayed),
                 target=int(text == "T" and not paired), origin=int(text == "O" and not paired),
                 open=int(text == "U" and not paired), reference=int("@" in row[action+"_ref"]), contact=int(contact),
                 extra_pair=int(paired), union=int(conflict), edge=int(row[action+"_edge"]), entered=int(entering),
                 follower=int(pulse), entered_pulse=int(entering and pulse), dependent=int(bool(denied)),
                 eligible=int(entering and pulse and not conflict))


class TestReserveEvidence(unittest.TestCase):
  def test_grid(self):
    cases = read("traffic_reserve_cases")
    expected = {(r["case"], c[0]) for r in read("traffic_probe_launch") for c in ("fresh", "delay", "burst") if r[c] == "True"}
    self.assertEqual(len(cases), 841)
    self.assertEqual(len({r["case"] for r in cases}), 297)
    self.assertEqual({(r["case"], r["timing"]) for r in cases}, expected)
    rows = read("traffic_reserve")
    self.assertEqual(len(rows), 48)
    for r in rows:
      sums = Counter()
      for row in cases:
        if row["kind"] == r["kind"][0] and (r["timing"] == "all" or row["timing"] == r["timing"][0]):
          sums.update(classification(row, r["mode"]))
      for field, value in sums.items():
        self.assertEqual(value, int(r[field]), (field, r["kind"], r["mode"], r["timing"]))
      self.assertEqual(int(r["cross"]), int(r["entered"])+int(r["initial"]))
      self.assertEqual(int(r["requests"]), sum(int(r[f]) for f in ("union", "target", "origin", "open")))

  def test_paired_and_previous(self):
    summary = {(r["kind"], r["mode"]): r for r in read("traffic_reserve") if r["timing"] == "all"}
    for old in read("traffic_response"):
      if (old["mode"], old["delay"], old["pulse"], old["motion"]) == ("coupled", "0.3", "1.0", "guard"):
        for key in ("requests", "reference", "union", "extra_pair", "contact", "moved"):
          self.assertEqual(summary[old["kind"], "base"][key], old[key])
    paired = read("traffic_reserve_pairs")
    self.assertEqual(len(paired), 36)
    for r in paired:
      self.assertEqual(int(r["after"])-int(r["before"]), int(r["added"])-int(r["removed"]))
      if r["scope"] == "all":
        new, old = (summary[r["kind"], r[f]] for f in ("mode", "vs"))
        self.assertEqual((r["before"], r["after"]), (old["union"], new["union"]))
        for key in ("target", "dependent", "entered_pulse", "reference", "helped"):
          self.assertEqual(int(new[key])-int(old[key]), int(r["gain_"+key])-int(r["loss_"+key]))

  def test_counterexamples(self):
    cases = {(int(r["case"]), r["timing"]): r for r in read("traffic_reserve_cases")}
    third = cases[335, "f"]
    self.assertEqual((third["f"], third["b"], third["now_pair"]), ("2131", "2135", "2131-2135@6.48934"))
    self.assertEqual((third["stay"], third["stay_pair"]), ("O", ""))
    self.assertGreater(float(third["rear"]), 0.)
    self.assertLess(float(third["third"]), 0.)
    for clock in "fdb":
      hidden = cases[258, clock]
      self.assertEqual((hidden["b"], hidden["actor"]), ("1686", "1684"))
      self.assertEqual((hidden["now_pair"], hidden["wide"], hidden["wide_pair"]), ("1682-1684@6.43612", "O", ""))
    added = cases[23, "f"]
    self.assertEqual((added["now"], added["wait"]), ("T", "134@5.26067t"))
    self.assertEqual((added["protected"], added["wait_retry"]), ("1", "0"))

  def test_wait_can_introduce_dependence(self):
    cases = {(int(r["case"]), r["timing"]): r for r in read("traffic_reserve_cases")}
    for timing in "db":
      r = cases[118, timing]
      self.assertEqual((r["veto"], r["protected"], r["wait_retry"]), ("1", "0", "1"))
      self.assertEqual((r["now"], r["now_deny"], r["wait"]), ("T", "", "U"))
      self.assertEqual((r["wait_pulse"], r["wait_deny"]), ("792", "792@4.93023"))
    self.assertEqual(cases[4, "f"]["now_deny"], "34@5.69658")
