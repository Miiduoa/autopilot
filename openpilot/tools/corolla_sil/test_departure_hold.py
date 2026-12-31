"""Synthetic observation and authority tests for the isolated lead-loss experiment."""
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from openpilot.tools.corolla_sil import departure_hold as dh, departure_metrics as met, lead_departure as ld


def arm(mode="depart"):
  memory = dh.Memory(mode)
  memory.step(True, True, 0., True, ld.Reading(5, 4., .0, 4., .0))
  return memory


class TestHold(unittest.TestCase):
  def test_grid_boundaries(self):
    self.assertEqual(len(set(dh.scenes())), 23)
    self.assertEqual(dh.Scenario("ghost", 1210, 5).back, 1215)
    for args in (("unknown",), ("exit",), ("exit", 1300, 100), ("ghost", 1201), ("roll8", 990),
                 ("ghost", None, 5), ("roll8", 1200, 0), ("ghost", 1200, 1), ("ghost", 1200, 1000)):
      with self.assertRaises(ValueError):
        dh.Scenario(*args)
    with self.assertRaises(ValueError):
      dh.Memory("unlisted")
    with self.assertRaises(ValueError):
      dh.capture(dh.Scenario("ghost"), "unknown", "progress")

  def test_no_reference_no_latch(self):
    ok = ld.Reading(0, 4., 0., 4., 0.)
    for observation in (None, replace(ok, track=-1), replace(ok, radar=math.nan), replace(ok, camera=4.51),
                        replace(ok, speed=.26), replace(ok, radar=8.5, camera=8.5), replace(ok, motion=-.26)):
      w = dh.Memory("depart")
      w.step(True, True, 0., True, observation)
      self.assertEqual(w.step(True, True, 0., True, None), dh.State(None, False))
    w = dh.Memory("depart")
    self.assertIsNone(w.step(True, False, 0., True, ok).distance)
    self.assertIsNone(w.step(True, True, 0., False, ok).distance)

  def test_latch_at_rest_persists_across_wheel_transition(self):
    for method in ("stopped", "depart"):
      w = arm(method)
      state = w.step(True, True, 0., True, None)
      self.assertEqual(state, dh.State(4., True))
      for i in range(400):
        self.assertEqual(w.step(True, False, 1., i % 5 == 0, ld.Reading(0, 6., 0., 6., 0.)), state)
      self.assertEqual(w.step(False, True, 0., False, None), dh.State(None, False))
      self.assertFalse(w.step(True, True, 0., True, None).latched)

  def test_eligibility_during_motion(self):
    self.assertFalse(arm("progress").step(True, True, 0., True, None).latched)
    self.assertFalse(arm("stopped").step(True, False, .01, True, None).latched)
    self.assertTrue(arm().step(True, False, .01, True, None).latched)
    w = arm()
    for _ in range(15):
      self.assertFalse(w.step(True, False, 25., False, None).latched)
    self.assertEqual(w.state.distance, .25)
    self.assertEqual(w.step(True, False, 25., True, None), dh.State(None, False))
    with self.assertRaises(ValueError):
      arm().step(True, False, math.inf, True, None)

  def test_filtered_speed_only_counts_forward_motion(self):
    w = arm()
    self.assertEqual(w.step(True, False, -.01, False, None).distance, 4.)
    self.assertEqual(w.step(True, True, .2, False, None).distance, 4.)
    self.assertAlmostEqual(w.step(True, False, .2, False, None).distance, 3.998)

  def test_wait_for_second_missing_delivery(self):
    w = arm("confirm")
    present = ld.Reading(5, 6., 0., 6., 0.)
    self.assertFalse(w.step(True, True, 0., True, None).latched)
    for _ in range(4):
      self.assertFalse(w.step(True, True, 0., False, None).latched)
    self.assertFalse(w.step(True, True, 0., True, present).latched)
    self.assertFalse(w.step(True, False, 1., True, None).latched)
    self.assertTrue(w.step(True, False, 1., True, None).latched)
    self.assertFalse(w.step(False, True, 0., False, None).latched)
    self.assertFalse(w.missing)

  def test_loss_of_authority_cancels_pending_confirmation(self):
    w = arm("confirm")
    w.step(True, True, 0., True, None)
    self.assertTrue(w.missing)
    w.step(False, True, 0., False, None)
    self.assertEqual(w.step(True, True, 0., True, None), dh.State(None, False))

  def test_synthetic_control_entry_preserves_previous_stops(self):
    # Exercise both nested decisions, including a newly pressed pedal between model deliveries.
    for signal in ("gasPressed", "brakePressed", "canValid", "accFaulted", "cruise", "active"):
      loop = object.__new__(dh.Loop)
      loop.history, loop.states, loop.hold, loop.reading = [], [], False, None
      loop.watch, loop.memory = ld.Watch("progress"), arm()
      loop.car = dh.sim.SimulatedCorolla()
      loop.car.frame = 1000
      loop.ordinary = loop.add_stop
      loop.long_update = Mock(side_effect=lambda *args: args[3])
      cs = SimpleNamespace(canValid=True, cruiseState=SimpleNamespace(enabled=True), accFaulted=False,
                           brakePressed=False, gasPressed=False, standstill=True, vEgo=0.)
      self.assertTrue(loop.decide(True, cs, 0., False, ()))
      loop.car.frame += 1
      if signal == "cruise":
        cs.cruiseState.enabled = False
      elif signal != "active":
        setattr(cs, signal, signal != "canValid")
      self.assertFalse(loop.decide(signal != "active", cs, 0., False, ()))
      self.assertEqual(loop.states[-1], dh.State(None, False))
      self.assertTrue(loop.decide(signal != "active", cs, 0., True, ()))

  def test_reject_unsupported_physics_replay(self):
    with self.assertRaises(ValueError):
      met.reconstruct((None, None, None, None, None), "slow", 68)
