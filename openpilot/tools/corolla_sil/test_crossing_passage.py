"""Boundary and time-order tests for the synthetic passage experiment."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_inward as sensor, crossing_passage as study, crossing_passage_margin as margin
from openpilot.tools.corolla_sil import crossing_pace as pace, crossing_passage_compare as compare, crossing_passage_response as response
from openpilot.tools.corolla_sil.test_crossing_pace import frame


def anchor(radius, sign=-1, line=20.4):
  return sensor.Reading(frame().original, () if radius is None else (sensor.Patch(sign, line, radius),))


def check(mode, observations, distance=20.4, last=(20.4,)):
  ledger = study.History(mode)
  for data in observations:
    assert not ledger.step(19., (20.4,), 20.4, data)
  return ledger.step(distance, last, None, None)


class TestHistory(unittest.TestCase):
  def test_single_inward_move(self):
    for mode, expected in zip(study.MODES, (False, True, False), strict=True):
      self.assertEqual(check(mode, [anchor(4.5), anchor(4.35), anchor(4.5)]), expected)
    with self.assertRaises(ValueError):
      study.History("unknown")

  def test_required_steps(self):
    for motions, expected in (((4.5, 4.4, 4.3), True), ((4.5, 4., 3.5), True), ((4.5, 4.4, 4.31), False),
                              ((4.5, 3.99, 3.7), False), ((4.5, 4.3, 4.39), False), ((4.5, 4.3, None, 4.1), False)):
      self.assertEqual(check("twice", [anchor(x) for x in motions]), expected)

  def test_different_side_or_position_insufficient(self):
    for sign, z in ((1, 20.4), (-1, 20.5)):
      self.assertFalse(check("twice", [anchor(4.5), anchor(4.3), anchor(4.1, sign, z)]))
    self.assertFalse(check("twice", [anchor(4.5), anchor(4.3), anchor(4.1)], last=(20.5,)))

  def test_first_sighting_behind_car_is_ignored(self):
    for mode in study.MODES:
      state = study.History(mode)
      for r in (4.5, 4.3, 4.1):
        self.assertFalse(state.step(20.41, (20.4,), None, anchor(r)))

  def test_two_steps_before_passage(self):
    state = study.History("twice")
    for r in (4.5, 4.3):
      self.assertFalse(state.step(20.3, (20.4,), 20.4, anchor(r)))
    self.assertFalse(state.step(20.4, (20.4,), None, anchor(4.1)))
    self.assertFalse(state.step(20.5, (20.4,), None, anchor(3.9)))

  def test_half_ticks_and_missing_advisories(self):
    state = study.History("twice")
    for r in (4.5, 4.3, 4.1):
      self.assertFalse(state.step(20.3, (20.4,), 20.4, anchor(r)))
      self.assertFalse(state.step(20.3, (20.4,), 20.4, None))
    self.assertTrue(state.step(20.4, (20.4,), None, anchor(None)))
    self.assertFalse(state.step(20.4, (), None, anchor(None)))
    self.assertFalse(state.step(20.4, (20.4,), None, anchor(4.3)))

  def test_finite_longitudinal_range(self):
    for policy in ("keep", "twice"):
      frames = [anchor(4.5), anchor(4.3), anchor(4.1)]
      for x, stop in ((20.39999, False), (20.4, True), (25.62999, True), (20.4+5.23, False), (25.65, False)):
        self.assertEqual(check(policy, frames, x), stop)

  def test_skip_primary_line(self):
    h = study.History("keep")
    self.assertFalse(h.step(17., (18.,), 18., anchor(None)))
    self.assertFalse(h.step(18., (18.,), None, anchor(None)))

  def test_no_prior_weakened(self):
    for speed, accel, pos, hold in product((0., .1, .5, 1., 3., 5.), (-3.25, 0., 2.), (None, 22.), (True, False)):
      entry = study.Entry(pos, pos is None, hold)
      a, stop = pace.action(entry, 21., speed, accel)
      req, flag = study.action(entry, 21., speed, accel)
      self.assertLessEqual(req, a)
      self.assertTrue(not stop or flag)
      if not hold:
        self.assertEqual((req, flag), (a, stop))

  def test_receipts_behind_exact_boundary(self):
    source = SimpleNamespace(scene=SimpleNamespace(end=6), capture=lambda i, travel: anchor(4.5-.15*i))
    for delay in (2, 5):
      a = study.Live(source, "roll", "twice", delay)
      for i in range(2*(delay+2)):
        a.at(i, 19.)
      self.assertEqual(a.history[-1], ((20.4,), ()))
      a.at(2*(delay+2), 20.35)
      self.assertEqual(a.history[-1], ((20.4,), (20.4,)))
      a.at(2*(delay+2)+1, 20.4)
      self.assertEqual(a.inputs[-1], study.Entry(None, False, True))


class TestScene(unittest.TestCase):
  def test_same_exposures_until_drift(self):
    for cm, start in zip(study.CM, study.NEAR[0], strict=True):
      blank = study.scene(cm, 0, "still", {})
      walk = study.scene(cm, start, "walk", {})
      for k, kind in enumerate(study.FAULT, 1):
        s = study.scene(cm, start, kind, {})
        self.assertEqual(s.geometry[:start+1+k], walk.geometry[:start+1+k])
        self.assertNotEqual(s.geometry[start+1+k], walk.geometry[start+1+k])
        self.assertEqual(s.geometry[start+6:], blank.geometry[start+6:])
        labels = s.scene.gt
        self.assertEqual(len(labels), 702)
        np.testing.assert_array_equal(labels, s.scene.gps_gt)
        if kind == "retreat":
          self.assertAlmostEqual(float(labels[labels[:, 1] == 2, 6].max()), -4.35)
        else:
          np.testing.assert_array_equal(labels, blank.scene.gt)

  def test_dimensions_and_invalid_inputs(self):
    self.assertEqual(tuple(len(set(study.designs(pair))) for pair in study.PAIRS), (69, 33, 33, 33))
    for args in ((240, 180, "still"), (240, 0, "walk"), (0, 180, "one"), (540, 210, "other")):
      with self.assertRaises(ValueError):
        study.scene(*args, {})


class TestApproach(unittest.TestCase):
  def test_only_current_surface_within_two_meters(self):
    source = SimpleNamespace(scene=SimpleNamespace(end=8), capture=lambda i, travel: anchor(4.5 if i < 2 else None))
    live = margin.Live(source, 2)
    for i in range(12):
      live.at(i, 18.39 if i < 5 else 18.4)
    self.assertTrue(all(isinstance(e, margin.Entry) for e in live.inputs))
    self.assertEqual([i for i, e in enumerate(live.inputs) if isinstance(e, margin.Entry) and e.close], [5, 6, 7])

  def test_does_not_override_selected_line(self):
    item = margin.Entry(21., False, False)
    self.assertEqual(margin.action(item, 20., .8, 0.), pace.action(item, 20., .8, 0.))
    with self.assertRaises(ValueError):
      margin.action(margin.Entry(21., False, True), 20., .8, 0.)

  def test_weaker_free_forecast_only(self):
    for speed in (.3, .8, 1.2, 3.):
      close = margin.Entry(None, True, True)
      far = margin.Entry(None, True, False)
      self.assertLessEqual(margin.action(close, 20., speed, 0.)[0], margin.action(far, 20., speed, 0.)[0])

  def test_onset_uses_waiting_control_only(self):
    result = SimpleNamespace(cols={"x": np.arange(3501)/100.})
    self.assertEqual(margin.onset(result, 240, 2), 197)
    result.cols["x"] = np.zeros(3501)
    with self.assertRaises(ValueError):
      margin.onset(result, 240, 2)


class TestResponse(unittest.TestCase):
  @staticmethod
  def example():
    t = np.arange(501)/100.
    c = {"x": 19.4+t, "v_true": np.ones(501), "a_true": np.zeros(501),
         "acc_sent": np.ones(501), "pcm_cmd": np.zeros(501), "a_target": np.zeros(501)}
    return SimpleNamespace(t=t, cols=c)

  def test_positive_does_not_imply_movement(self):
    trial = self.example()
    trial.cols["pcm_cmd"][[98, 106, 122]] = .4
    trial.cols["acc_sent"][106] = 0.
    data = response.pulse(trial, trial, 240, .5, 2., 2.)
    self.assertAlmostEqual(data["front_s"], 1.)
    self.assertEqual(data["positive_s"], 1.22)
    self.assertIsNone(data["accelerating_s"])
    trial.cols["a_true"][132] = .02
    data = response.pulse(trial, trial, 240, .5, 1.30, 1.30)
    self.assertIsNone(data["accelerating_s"])

  def test_first_common_deadline(self):
    base, trial = self.example(), self.example()
    trial.cols["a_target"][103] = -.5
    trial.cols["pcm_cmd"][105] = -.5
    trial.cols["v_true"][111:] = .99
    early = response.pulse(trial, base, 240, .5, 2., 1.10)
    self.assertEqual(early["new_target_s"], 1.03)
    self.assertEqual(early["new_pcm_s"], 1.05)
    self.assertIsNone(early["new_speed_s"])
    full = response.pulse(trial, base, 240, .5, 2., 2.)
    self.assertEqual(full["new_speed_s"], 1.11)
    trial.cols["pcm_cmd"][105] = 0.
    with self.assertRaises(ValueError):
      response.pulse(trial, base, 240, .5, 2., 2.)

  def test_bad_input_before_model_change(self):
    trial = self.example()
    for k in ("accel_cmd", "permit_braking"):
      trial.cols[k] = np.zeros(501)
    live = [margin.Entry(None, False, False)]*100
    compare.verify((trial, live), (trial, list(live)), .3)
    broken = list(live)
    broken[6] = margin.Entry(None, True, True)
    with self.assertRaises(ValueError):
      compare.verify((trial, live), (trial, broken), .3)


if __name__ == "__main__":
  unittest.main()
