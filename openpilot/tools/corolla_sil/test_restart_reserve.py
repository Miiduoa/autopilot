"""Focused sensitivity tests on isolated numerical and data-selection components."""
from dataclasses import replace
from itertools import product
import math
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import cruise_restart as cr, departure_hold as dh, plant, rebound_follow
from openpilot.tools.corolla_sil import restart_curves as curves, restart_metrics as mt, restart_rear, restart_reserve as rr


class TestReserve(unittest.TestCase):
  def test_grid(self):
    full = list(rr.grid())
    self.assertEqual((len(full), len(set(full))), (108, 108))
    for vehicle, mode in product(cr.PLANTS, rr.MODES):
      self.assertEqual(sum(t.vehicle == vehicle and t.mode == mode for t in full), 27)
    t = full[0]
    for field in ("vehicle", "profile", "mode"):
      with self.assertRaises(ValueError):
        replace(t, **{field: "other"})

  def test_bounds_and_authority(self):
    state = dh.State(2., False)
    for ready, stop in product((False, True), repeat=2):
      self.assertEqual(rr.pace("receipt", state, ready, stop, 1.), 1.)
      self.assertEqual(rr.pace("pace", state, ready, stop, 1.), .55 if ready and not stop else 1.)
      self.assertEqual(rr.pace("pace", dh.State(None, False), ready, stop, 1.), 1.)
      self.assertEqual(rr.pace("pace", replace(state, latched=True), ready, stop, .2), 0. if ready and not stop else .2)
      for x in (0., -.1, -2.5):
        self.assertEqual(rr.pace("pace", state, ready, stop, x), x)
    for value in (math.nan, math.inf, -math.inf):
      with self.assertRaises(ValueError):
        rr.pace("pace", state, True, False, value)
    with self.assertRaises(ValueError):
      rr.pace("other", state, True, False, 1.)

  def test_independent_changes(self):
    for vehicle, name in product(cr.PLANTS, rr.PROFILES):
      base = cr.PLANTS[vehicle]
      p = rr.Trial(vehicle, name, "receipt", dh.Scenario("ghost", 1400)).after_stop()
      self.assertAlmostEqual(p.brake_delay-base.brake_delay, .10 if name in ("delay", "both") else 0.)
      self.assertAlmostEqual(p.brake_tau-base.brake_tau, .15 if name in ("lag", "both") else 0.)
      self.assertAlmostEqual(p.launch_delay-base.launch_delay, {"late": .2, "early": -.2}.get(name, 0.))
      self.assertEqual(replace(p, brake_delay=base.brake_delay, brake_tau=base.brake_tau, launch_delay=base.launch_delay), base)

  def test_keep_request_history(self):
    a, b = (plant.CorollaPlant(v0=5.) for _ in range(2))
    delay = replace(a.p, brake_delay=.25)
    rr.reserve_history(b, delay)
    self.assertEqual(b.requests.maxlen, 26)
    for k in range(50):
      for car in (a, b):
        car.step(-k*.05, True)
      self.assertEqual((a.x, a.v, a.a), (b.x, b.v, b.a))
    b.p = delay
    last = b.a_act
    b.step(-2.5, True)
    self.assertAlmostEqual(b.a_act, last+(.01/.15)*(-1.25-last))
    with self.assertRaises(ValueError):
      rr.reserve_history(b, delay)

  def test_obstacle(self):
    x = np.arange(cr.END)*.02
    v = np.full(cr.END, 2.)
    row = mt.obstacle(x, v, 23.51)
    self.assertAlmostEqual(row["contact_s"], 11.755)
    self.assertAlmostEqual(row["impact_kph"], 7.2)
    self.assertIsNone(row["end_kph"])
    row = mt.obstacle(x, v, 80.)
    self.assertIsNone(row["contact_s"])
    self.assertAlmostEqual(row["gap_m"], 80.-x[-1])
    self.assertAlmostEqual(row["end_kph"], 7.2)
    for location in (math.inf, math.nan, 20., 19.):
      with self.assertRaises(ValueError):
        mt.obstacle(x, v, location)
    with self.assertRaises(ValueError):
      mt.obstacle(x[:-1], v, 23.51)

  def test_frozen_command_replay(self):
    t = next(iter(rr.grid()))
    n = cr.START+5
    cols = {f: np.zeros(n) for f in ("acc_sent", "cancel_req", "pcm_cmd", "permit_braking", "x", "v_true", "a_true")}
    cols["pcm_cmd"][:] = -2.5
    cols["permit_braking"][:] = 1.
    row = SimpleNamespace(t=range(n), cols=cols)
    record = row, [], [], [], 0.
    _, v = mt.replay(t, record, exact=False)
    self.assertFalse(v[-1])
    with self.assertRaises(ValueError):
      mt.replay(t, record, exact=True)
    cols["pcm_cmd"][25] = -.1
    with self.assertRaises(ValueError):
      mt.replay(t, record, exact=False)
    cols["pcm_cmd"][:] = 0.
    with self.assertRaises(ValueError):
      mt.replay(t, record, exact=False)

  def test_matched_rear(self):
    v = np.linspace(1.8, 0., 200)
    for wait, braking in product(rebound_follow.REACTIONS, rebound_follow.BRAKES):
      np.testing.assert_array_equal(restart_rear.follow(v, wait, braking, v[0]), rebound_follow.follow(v, wait, braking))
      w = restart_rear.follow(v, wait, braking, 2.)
      n = round(wait*100)
      self.assertTrue(np.all(w[:n+1] == 2.))
      self.assertAlmostEqual(w[n+1], 2.-braking*.01)
    self.assertEqual(v[0], 1.8)
    for bad in (math.nan, -1.):
      with self.assertRaises(ValueError):
        restart_rear.follow(v, .5, 1., bad)
    with self.assertRaises(ValueError):
      restart_rear.follow(v[:10], .5, 1., 2.)


class TestCues(unittest.TestCase):
  @staticmethod
  def sample():
    a = np.zeros((50, 6))
    a[:, (0, 5)] = 1.
    a[:, 1] = 4.
    a[10:, 2] = .6
    return a

  def test_full_sequence(self):
    a = self.sample()
    c, = curves.select(3, "test", a)
    self.assertEqual((c.segment, c.group, c.onset), (3, "test", 10))
    self.assertAlmostEqual(c.mismatch, 39*.06)
    original = cr.Trial("test", 8).scenario().targets[0].speed
    t, v = c.script(original)
    self.assertEqual((t[3], t[4], t[-1]), (10., 10.1, 14.))
    self.assertEqual((v[3], v[4], v[-1]), (0., .6, .6))
    self.assertEqual(original[0][-1], 14.)
    self.assertEqual(len(original[0]), 6)

  def test_drop_switch_and_noise(self):
    for row, col, value in [(0, 0, 0.), (9, 1, 8.15), (0, 2, .26), (0, 3, -.15), (20, 5, 2.), (49, 0, 0.),
                            (49, 2, -.26), (42, 1, math.nan)]:
      a = self.sample()
      a[row, col] = value
      self.assertFalse(list(curves.select(2, "test", a)))
    self.assertFalse(list(curves.select(2, "test", self.sample()[:-1])))
    with self.assertRaises(ValueError):
      list(curves.select(2, "test", self.sample()[:, :5]))

  def test_screen_repository(self):
    selected = list(curves.cues())
    self.assertEqual([(c.segment, c.onset) for c in selected], [(33, 510), (48, 476), (255, 451), (400, 183)])
    self.assertEqual(len(list(curves.grid())), 32)
    self.assertEqual(selected[-1].row()["negative"], 12)
    self.assertGreater(selected[-1].mismatch, 3.)
    with self.assertRaises(ValueError):
      selected[0].script(([0., 10.], [5., 0.]))
    with self.assertRaises(ValueError):
      replace(selected[0], speed=(1.,)).script(([0., 10.], [5., 0.]))
