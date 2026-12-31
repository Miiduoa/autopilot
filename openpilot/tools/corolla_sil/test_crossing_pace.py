"""Synthetic restart invariants, including indistinguishable walking and stationary histories."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as body, crossing_inward as inward, crossing_inward_sil as old
from openpilot.tools.corolla_sil import crossing_pace as study, crossing_pace_score as score, crossing_pace_window as window
from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_station as station


def frame(side=4.5, block=False, span=12.):
  base = body.Frame(rays.Evidence(), buffer=3 if block else 0, long=span)
  return inward.Reading(station.Sample(base), () if side is None else (inward.Patch(-1, 20.4, side),))


def sequence(items, mode, delay, path=None):
  live = study.Live(SimpleNamespace(capture=lambda i, x: items[i]), mode, delay)
  for j in range(2*len(items)):
    live.at(j, 15. if path is None else path[j])
  return live


class TestPacing(unittest.TestCase):
  def test_one_second_pause_after_release(self):
    items = [frame(block=True)]+[frame()]*18
    for delay in (2, 5):
      for mode, n in (("pause", 11), ("guard", 1), ("roll", 1)):
        result = sequence(items, mode, delay)
        stops = [j for j, step in enumerate(result.inputs) if step.line is not None]
        self.assertEqual(stops, list(range(2*delay, 2*(delay+n))))
        self.assertEqual(result.inputs[2*(delay+n)].pace, mode == "roll")
        self.assertFalse(any(step.line is not None and step.pace for step in result.inputs))

  def test_require_prior_hold_and_current_surface(self):
    for items in ([frame()]*12, [frame(block=True), frame(None)]+[frame()]*10):
      guarded = sequence(items, "guard", 2)
      self.assertEqual(sequence(items, "pause", 2).inputs, guarded.inputs)

  def test_prior_stop_must_become_clear_first(self):
    items = [frame(block=True)]+[frame(span=0.)]*5+[frame()]*12
    for mode, last in (("guard", 7), ("pause", 17)):
      held = sequence(items, mode, 2).sent
      self.assertEqual([i for i, x in enumerate(held) if x], list(range(2, last+1)))

  def test_repeated_warning_restarts_pause(self):
    sensor = [frame(block=i in (0, 5)) for i in range(23)]
    held = sequence(sensor, "pause", 5)
    self.assertEqual([i for i, x in enumerate(held.sent) if x], list(range(5, 21)))

  def test_motion_retains_priority_while_held_and_after_loss(self):
    items = [frame(block=True), frame(4.35)]+[frame(None)]*16
    for mode in study.MODES:
      live = sequence(items, mode, 2)
      self.assertIn(20.4, live.sent[3])
      self.assertEqual(live.inputs[6], study.Input(18. if mode == "pause" else 20.4, False))
      self.assertEqual(live.inputs[-1], study.Input(20.4, False))

  def test_no_forward_pace_after_passing_position(self):
    path = [17.]*8+[18.01, 20.399, 20.4, 20.41]
    log = sequence([frame()]*6, "roll", 2, path)
    self.assertEqual([step.pace for step in log.inputs], [False]*4 + [True]*6 + [False]*2)
    held = sequence([frame(block=True)]+[frame()]*5, "pause", 2, path)
    self.assertEqual(held.inputs[7].line, 18.)
    self.assertIsNone(held.inputs[8].line)

  def test_delay_and_stationary_control_timing(self):
    for delay in (2, 5):
      n = 8
      for mode in study.MODES:
        moving = sequence([frame()]*n+[frame(4.3)]*7, mode, delay)
        still = sequence([frame()]*15, mode, delay)
        t = 2*(n+delay)
        self.assertEqual(moving.inputs[:t], still.inputs[:t])
        self.assertEqual(moving.inputs[t], study.Input(20.4, False))
        self.assertIsNone(still.inputs[t].line)

  def test_original_request_is_the_upper_bound(self):
    for v in (0., .1, .6, 1., 1.1, 3.):
      for a in (-2., 0., 1.):
        paced, stop = study.action(study.Input(None, True), 12., v, a)
        self.assertLessEqual(paced, a+.5)
        self.assertLessEqual(paced, .5)
        self.assertFalse(stop)
        self.assertEqual(study.action(study.Input(None, False), 12., v, a), (a+.5, False))
        self.assertEqual(study.action(study.Input(18., False), 12., v, a), study.replay.forecast(12., v, a, 18., True, None))

  def test_invalid_actions(self):
    for item in (study.Input(20., True), study.Input(12., False), study.Input(np.inf, False)):
      with self.assertRaises(ValueError):
        study.action(item, 12., 0., 0.)
    with self.assertRaises(ValueError):
      study.action(study.Input(None, True), 0., np.nan, 0.)
    with self.assertRaises(ValueError):
      study.sensor("z240_180", {}, {})
    with self.assertRaises(ValueError):
      study.Live(None, "never", 2)

  def test_extra_tracks(self):
    self.assertEqual(len(study.CASES), 55)
    for name in study.EXTRA:
      cm, onset = map(int, name[1:].split("_"))
      src = study.sensor(name, {}, {})
      control = old.Sensor(f"z{cm}_0", {}, {})
      gt = src.scene.gt
      person = gt[gt[:, 1] == 2]
      self.assertEqual(src.raw.image[:onset+1], control.raw.image[:onset+1])
      self.assertNotEqual(src.raw.image[onset+1], control.raw.image[onset+1])
      np.testing.assert_allclose(person[:, 6], np.clip((np.arange(251)-onset)*.15, 0., 4.8)-4.8, atol=1e-10)
      np.testing.assert_allclose(person[:, 8]-1.8, 18.+cm/100.)
      self.assertEqual(person.shape[0], 251)

  def test_bad_paired_change(self):
    with self.assertRaises(ValueError):
      score.paired("roll", (None, [study.Input(18., False)]), (None, [study.Input(None, False)]), [])


class TestBounds(unittest.TestCase):
  def test_pause_delay_does_not_apply_at_standstill(self):
    trial = SimpleNamespace(cols={"v_true": np.ones(2501)})
    self.assertEqual(window.first_effect(trial, "nominal", 1000), 1005)
    self.assertEqual(window.first_effect(trial, "slow", 1000), 1015)
    trial.cols["v_true"][1007] = 0.
    self.assertEqual(window.first_effect(trial, "nominal", 1000), 1005)
    self.assertEqual(window.first_effect(trial, "slow", 1000), 1000)

  def test_interval_encoding(self):
    self.assertEqual(window.ranges([]), "")
    self.assertEqual(window.ranges([150, 151, 153, 160, 161]), "15.0-15.1|15.3-15.3|16.0-16.1")
    self.assertEqual(window.script(240, 3., 145), "run24")
    self.assertEqual(window.script(900, 1.5, 165), "z900_165")
    self.assertIsNone(window.script(720, 3., 145))

  def test_both_limits_can_fail(self):
    t = np.arange(2501)/100.
    trial = SimpleNamespace(t=t, cols={"x": 5.5+t, "v_true": np.ones_like(t)})
    walk = window.probe(trial, "nominal", 5, 240, 1.5, 145)
    run = window.probe(trial, "nominal", 5, 240, 3., 145)
    self.assertEqual(walk["receipt_s"], 15.1)
    self.assertEqual(walk["effect_s"], 15.15)
    self.assertEqual(walk["entry_s"], 16.9)
    self.assertEqual(run["entry_s"], 15.7)
    self.assertEqual(run["limited"], 1)
    self.assertLess(run["rear2_m"], walk["rear2_m"])
    self.assertEqual(run["stop_m"], walk["stop_m"])
    for bad in ((145, 2.), (100, 1.5)):
      with self.assertRaises(ValueError):
        window.probe(trial, "nominal", 5, 240, bad[1], bad[0])


if __name__ == "__main__":
  unittest.main()
