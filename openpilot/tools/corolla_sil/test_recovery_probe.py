"""Check the isolated release probe, including guard expiry and unchanged original behavior."""
from typing import Any, cast
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.controls.lib import longitudinal_planner as lp
from openpilot.tools.corolla_sil import moving_replay as mr, recovery_probe as probe, recovery_single
from openpilot.tools.corolla_sil.moving_gate import Virtual


class TestRecoveryProbe(unittest.TestCase):
  def test_expiry_reacquisition_and_no_initial_trigger(self):
    for duration in probe.DURATIONS:
      state = probe.Recovery(duration)
      for present in (False, False, True, True):
        self.assertEqual(state.step(present, 15., 15., .5), (.5, False))
      for _ in range(3):
        for i in range(duration + 2):
          expected = (0., True) if i < duration else (.5, False)
          self.assertEqual(state.step(False, 15., 15., .5), expected)
        self.assertEqual(state.step(True, 15., 15., .5), (.5, False))
      if duration:
        self.assertEqual(state.step(False, 15., 15., .5), (0., True))
        self.assertEqual(state.step(True, 15., 15., .5), (.5, False))
        self.assertEqual(state.remaining, 0)
        self.assertEqual(state.step(False, 15., 15., .5), (0., True))
        self.assertEqual(state.remaining, duration-1)

  def test_braking_unchanged_positive_candidate_never_increased(self):
    state = probe.Recovery(60)
    for speed in (0., 10., 14.75, 15., 15.5):
      for request in (-3., -.1, 0., .1, .5, 2.):
        state.step(True, speed, 15., request)
        result, selected = state.step(False, speed, 15., request)
        self.assertTrue(selected)
        if request <= 0.:
          self.assertEqual(result, request)
        else:
          self.assertGreaterEqual(result, 0.)
          self.assertLessEqual(result, request)
          self.assertEqual(result, min(request, max(15.-speed, 0.)))

  def test_invalid_inputs(self):
    for wrong in (1, 59, -1, 61, True, 20.):
      with self.assertRaises(ValueError):
        probe.Recovery(cast(Any, wrong))
    state = probe.Recovery(20)
    for args in ((True, np.inf, 15., 1.), (False, 0., np.nan, 1.), (True, 10., 15., -np.inf), (1, 0., 1., 0.)):
      with self.assertRaises(ValueError):
        state.step(*cast(Any, args))
    self.assertEqual(state.remaining, 0)
    self.assertFalse(state.had_line)

  def test_unmodified_plant_and_commands_until_first_divergence(self):
    scene = recovery_single.scene_for(54)
    # Keep the simulation short and include the first release and its effects.
    scene = mr.Window(scene.key, 0, 22, scene.speed, scene.poses[:23], scene.gt, scene.gps_gt)
    plan = Virtual(((),) * 10 + ((53.5,),) + ((),) * 12, False, recheck=True)
    original = lp.get_cruise_accel
    metrics, ref, decisions = mr.execute(scene, plan, "nominal")
    neutral, base, zero = probe.trial(scene, plan, "nominal", 0)
    self.assertIs(original, lp.get_cruise_accel)
    self.assertEqual(decisions, zero)
    self.assertEqual(metrics, {k: neutral[k] for k in metrics})
    for k in ref.cols:
      np.testing.assert_array_equal(ref.cols[k], base.cols[k])
    _, result, actions = probe.trial(scene, plan, "nominal", 60)
    self.assertIs(original, lp.get_cruise_accel)
    self.assertEqual(actions[:28], decisions[:28])
    self.assertEqual(probe.count(result, 1.399)["changed_ticks"], 0)
    self.assertEqual(probe.count(result, 1.4), {"probe_ticks": 1, "changed_ticks": 1, "first_reduction_s": 1.4})
    recovery_single.check_prefix(result, ref, 1.4)
    with self.assertRaises(ValueError):
      recovery_single.check_prefix(result, ref, None)
    self.assertLess(result.cols["a_target"][140], ref.cols["a_target"][140])
    self.assertLess(result.cols["v_true"][-1], ref.cols["v_true"][-1])

  def test_no_residual_hook_after_exception(self):
    scene = recovery_single.scene_for(36)
    blank = Virtual(((),) * 81, False)
    original = lp.get_cruise_accel
    with patch.object(probe.Recovery, "step", side_effect=RuntimeError("injected failure")):
      with self.assertRaisesRegex(RuntimeError, "injected failure"):
        probe.trial(scene, blank, "slow", 20)
    self.assertIs(original, lp.get_cruise_accel)

  def test_non_desktop_refused_before_construction(self):
    with patch.object(probe, "PC", False), self.assertRaisesRegex(RuntimeError, "Desktop"):
      probe.Comparison(Virtual(((),), False), 10., "slow", duration=20)
