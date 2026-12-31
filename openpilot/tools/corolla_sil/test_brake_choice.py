"""Same-input decisions and state isolation checks, with no vehicle hardware."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from openpilot.tools.corolla_sil import brake_choice as bc, brake_metrics as metrics, departure_hold as dh, sim

BASE = bc.Estimate(-.95116, False, -.53664, .0098, -.52684, True)
EXTRA = bc.Estimate(-.97116, True, -.53664, .0107, -.52594, True)


def fake_loop(**kwargs):
  loop = bc.Loop.__new__(bc.Loop)
  vars(loop).update(kwargs)
  return loop


class TestBrakeChoice(unittest.TestCase):
  def test_control_reversal(self):
    for method in bc.ALL:
      self.assertFalse(bc.compare(method, BASE, replace(EXTRA, control=-.43, pcm=-.55), rest=True))
      self.assertTrue(bc.compare(method, BASE, replace(EXTRA, pcm=BASE.pcm)))

  def test_postprocessing_reversal(self):
    self.assertTrue(bc.compare("command", BASE, EXTRA))
    self.assertFalse(bc.compare("receipt", BASE, EXTRA))
    self.assertFalse(bc.compare("rest", BASE, EXTRA))
    self.assertTrue(bc.compare("rest", BASE, EXTRA, rest=True))
    self.assertFalse(bc.compare("receipt", BASE, EXTRA, rest=True))
    self.assertFalse(bc.compare("rest", BASE, replace(EXTRA, pcm=.001), rest=True))

  def test_permission_preserved(self):
    revoke = replace(EXTRA, pcm=-.7, permit=False)
    for method in ("receipt", "rest"):
      self.assertFalse(bc.compare(method, BASE, revoke, rest=True))

  def test_before_delivery(self):
    for method in bc.ALL:
      self.assertTrue(bc.compare(method, bc.Estimate(.01, False), bc.Estimate(-.01, True)))
    with self.assertRaises(ValueError):
      bc.compare("override", BASE, EXTRA)
    with self.assertRaises(ValueError):
      bc.capture(dh.Scenario("ghost"), "unknown", "command")

  def test_unrounded(self):
    assert BASE.pcm is not None
    extra = replace(EXTRA, pcm=BASE.pcm+.00001)
    assert extra.pcm is not None
    self.assertEqual(round(extra.pcm, 3), round(BASE.pcm, 3))
    self.assertFalse(bc.compare("receipt", BASE, extra))

  def test_copies_do_not_integrate_twice(self):
    car = SimpleNamespace(frame=1)
    gains = SimpleNamespace(kiBP=[0.], kiV=[.5])
    cp = SimpleNamespace(longitudinalTuning=gains, stopAccel=-2.)
    controller = sim.LongControl(cp, SimpleNamespace(enableGasInterceptor=False))
    controller.pid.i = .02
    loop = SimpleNamespace(LoC=controller, car=car, CI=SimpleNamespace(CC=SimpleNamespace(frame=1)))
    cs = SimpleNamespace(vEgo=2., aEgo=0., brakePressed=False, cruiseState=SimpleNamespace(standstill=False))
    estimates = [bc.estimate(loop, cs, -.8, flag, (-2., 1.)) for flag in (False, True, False)]
    self.assertEqual(estimates[0], estimates[2])
    self.assertNotEqual(estimates[0], estimates[1])
    self.assertIsNone(estimates[0].pcm)
    self.assertEqual((controller.pid.i, controller.last_output_accel, controller.long_control_state), (.02, 0., sim.LongCtrlState.off))
    car.frame = 2
    with self.assertRaises(ValueError):
      bc.estimate(loop, cs, -.8, True, (-2., 1.))
    car.frame = loop.CI.CC.frame = 3
    loop.CI.CS = None
    loop.CI.CC.pitch = SimpleNamespace(x=.02)
    with self.assertRaises(ValueError):
      bc.estimate(loop, cs, -.8, True, (-2., 1.))

  def test_keep_upstream_and_clear_memory(self):
    update = Mock(return_value=-.5)
    for active, latched, raw, held in ((True, True, False, True), (True, False, True, False),
                                       (False, False, False, False), (True, False, False, False)):
      loop = fake_loop(history=[(active, True, None, raw, held)], states=[dh.State(None, latched)], moved=True, update_once=update)
      cs = SimpleNamespace(standstill=True)
      actual = bc.Loop.evaluate(loop, active, cs, 1., raw or held or latched, (-2., 1.))
      self.assertEqual(actual, -.5)
      self.assertEqual(loop.moved, latched)
      update.assert_called_once_with(active, cs, 1., raw or held, (-2., 1.))
      update.reset_mock()
      with self.assertRaises(ValueError):
        bc.Loop.evaluate(loop, active, cs, 1., not (raw or held or latched), (-2., 1.))

  def test_rest_needs_new_movement(self):
    update = Mock()
    loop = fake_loop(history=[], states=[dh.State(1., True)], moved=False, method="rest",
                     decisions=[], update_once=update, car=SimpleNamespace(frame=0))
    for frame, stopped in enumerate((True, False, True)):
      loop.history.append((True, stopped, None, False, False))
      loop.car.frame = frame*3
      with patch.object(bc, "estimate", side_effect=[BASE, EXTRA]):
        bc.Loop.evaluate(loop, True, SimpleNamespace(standstill=stopped), 1., True, (-2., 1.))
    self.assertEqual([d.used for d in loop.decisions], [False, False, True])
    self.assertEqual(update.call_count, 3)
    with self.assertRaises(ValueError):
      bc.Loop.evaluate(loop, False, SimpleNamespace(standstill=True), 1., True, (-2., 1.))

  def test_switch_counts_are_not_launch_counts(self):
    cols = {"v_true": np.array([1., 0., 0., 0., .1, 0.]), "long_state": np.array([1, 2, 1, 2, 1, 2]),
            "acc_sent": np.array([1, 0, 0, 1, 0, 0]), "pcm_cmd": np.array([.2, .2, .2, -.2, -.2, -.2])}
    row = metrics.changes(cols, 0, 1)
    self.assertEqual((row["rest_switches"], row["switches"], row["rest_positive"], row["rest_packets"]), (2, 5, 0, 1))
    self.assertEqual(row["relaunch_s"], .04)
    self.assertIsNone(metrics.changes(cols, 0, None)["rest_max"])
