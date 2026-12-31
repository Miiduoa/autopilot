"""Reported state and observed proximity are separate from physical scoring in the SIL."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from openpilot.tools.corolla_sil import lead_departure as ld


def sample(gap=4., ident=0, speed=0.):
  return ld.Reading(ident, gap, speed, gap, speed)


def arm(mode="pair"):
  w = ld.Watch(mode)
  for _ in range(5):
    w.step(True, True, sample())
  return w


class TestLeadDeparture(unittest.TestCase):
  def test_missing_without_anchor(self):
    w = ld.Watch("pair")
    self.assertFalse(w.step(True, True, None))
    for r in (sample(8.1), sample(speed=.4), sample(4., -1), replace(sample(), camera=6.)):
      self.assertFalse(w.step(True, True, r))
      self.assertIsNone(w.anchor)
    self.assertFalse(w.step(True, True, None))

  def test_only_received_stops(self):
    for mode in (*ld.MODES, "progress"):
      for available, stopped in ((True, False), (False, True), (False, False)):
        watch = arm(mode)
        self.assertFalse(watch.step(available, stopped, None))
        self.assertIsNone(watch.anchor)
        self.assertFalse(watch.step(True, True, None))

  def test_no_timeout_clearance(self):
    for mode in (*ld.MODES, "progress"):
      w = arm(mode)
      for _ in range(400):
        self.assertEqual(w.step(True, True, None), mode != "base")

  def test_reacquisition_counts_deliveries(self):
    w = arm()
    self.assertTrue(w.step(True, True, None))
    self.assertTrue(w.step(True, True, sample()))
    self.assertTrue(w.step(True, True, sample()))
    self.assertTrue(w.step(True, True, replace(sample(), motion=2.)))
    self.assertEqual([w.step(True, True, sample()) for _ in range(3)], [True, True, False])

  def test_id_jump_restarts_confirmation(self):
    w = arm()
    self.assertTrue(w.step(True, True, None))
    results = [w.step(True, True, sample(11., i)) for i in (4, 4, 5, 5, 5)]
    self.assertEqual(results, [True, True, True, True, False])

  def test_track_switch_and_jump_hold(self):
    for r in (sample(12.), sample(4., 8)):
      for dropped in (True, False):
        w = arm("path")
        if dropped:
          self.assertTrue(w.step(True, True, None))
        self.assertTrue(all(w.step(True, True, r) for _ in range(10)))
        self.assertTrue(w.broken)
        self.assertTrue(w.step(True, True, sample()))
        self.assertFalse(w.step(False, True, None))
        self.assertFalse(w.broken)

  def test_both_hypotheses_fit_smooth_motion(self):
    for mode in ("path", "progress"):
      w = arm(mode)
      votes = [w.step(True, True, sample(4.+i*.1, 0, 2.)) for i in range(1, 16)]
      self.assertFalse(w.broken)
      self.assertEqual(votes[0], mode == "progress")
      self.assertFalse(votes[-1])
      self.assertTrue(w.step(True, True, None))

  def test_progress_needs_both(self):
    w = arm("progress")
    for g in np.arange(4., 5., .1):
      self.assertTrue(w.step(True, True, replace(sample(g), camera=g-.2)))
    self.assertFalse(w.step(True, True, sample(5.)))

  def test_reject_invalid_readings(self):
    for r in (sample(0.), sample(-1.), sample(50.), sample(np.nan), sample(speed=np.inf),
              replace(sample(), camera=np.inf), replace(sample(), speed=.76), replace(sample(), camera=3.49)):
      self.assertFalse(r.agrees())
    self.assertTrue(replace(sample(), camera=3.5, speed=.75).agrees())

  def test_invalid_vision_is_not_confirmation(self):
    lead = SimpleNamespace(prob=1., x=[4.+ld.sim.RADAR_TO_CAMERA], y=[0.], v=[0.])
    radar = SimpleNamespace(points=[SimpleNamespace(trackId=0, dRel=4., yRel=0., vRel=0.)])
    model = SimpleNamespace(leadsV3=[lead])
    reading = ld.read(radar, model)
    self.assertTrue(reading.agrees())
    self.assertAlmostEqual(reading.camera, 4., places=12)
    for name, invalid in (("x", []), ("y", [np.nan]), ("v", []), ("prob", np.nan), ("prob", .49), ("prob", 1.1)):
      with patch.object(lead, name, invalid):
        self.assertIsNone(ld.read(radar, model))
    model.leadsV3 = []
    self.assertIsNone(ld.read(radar, model))

  def test_ordinary_stop_is_not_released(self):
    loop = object.__new__(ld.Loop)
    loop.ordinary = Mock(side_effect=lambda *args: args[3])
    loop.watch, loop.car, loop.hold, loop.reading = arm(), ld.sim.SimulatedCorolla(), False, sample()
    loop.car.frame = 5
    loop.history = []
    cs = SimpleNamespace(canValid=True, cruiseState=SimpleNamespace(enabled=True), accFaulted=False,
                         brakePressed=False, gasPressed=False, standstill=True)
    self.assertTrue(loop.decide(True, cs, 0., True, ()))
    self.assertFalse(loop.decide(True, cs, 0., False, ()))
    loop.reading = None
    self.assertTrue(loop.decide(True, cs, 0., False, ()))
    loop.car.frame += 1
    loop.reading = sample()
    self.assertTrue(loop.decide(True, cs, 0., False, ()))
    cs.brakePressed = True
    self.assertFalse(loop.decide(True, cs, 0., False, ()))
    self.assertIsNone(loop.watch.anchor)

  def test_drop_authority_between_images(self):
    for key, value in (("canValid", False), ("accFaulted", True), ("gasPressed", True), ("standstill", False)):
      loop = object.__new__(ld.Loop)
      loop.ordinary = Mock(side_effect=lambda *args: args[3])
      loop.watch, loop.car, loop.hold = arm("path"), ld.sim.SimulatedCorolla(), True
      loop.car.frame = 11
      loop.history, loop.reading = [], None
      cs = SimpleNamespace(canValid=True, cruiseState=SimpleNamespace(enabled=True), accFaulted=False,
                           brakePressed=False, gasPressed=False, standstill=True)
      setattr(cs, key, value)
      self.assertFalse(loop.decide(True, cs, 0., False, ()))
      self.assertIsNone(loop.watch.anchor)

  def test_strict_choice(self):
    with self.assertRaises(ValueError):
      ld.Watch("unused")
    with self.assertRaises(ValueError):
      ld.original("unobserved")
    for name in ld.CASES:
      sc = ld.original(name).scenario()
      self.assertEqual(sc.targets[0].travelled(10.), 12.5)
      self.assertFalse(sc.e2e_brakes_for_targets or sc.model_foresees)
