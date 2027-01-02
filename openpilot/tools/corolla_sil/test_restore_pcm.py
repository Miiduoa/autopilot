"""Regression cases for the isolated prediction, packet accounting and plant timing."""
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_restore as sim, plant
from openpilot.tools.corolla_sil import restore_pcm as pcm, restore_pcm_audit as audit, restore_pcm_loop as loop, restore_pcm_stages as stages


class TestObserver(unittest.TestCase):
  def test_causal_first_release_and_expiry(self):
    with self.assertRaises(ValueError):
      loop.Forecast("unknown")
    waiting = sim.Item(18., False, False, False)
    free = sim.Item(None, False, False, False)
    normal = sim.cautious(free, 17., .3, 0.)
    forecast = loop.Forecast("creep")
    self.assertEqual(forecast(free, 17., .3, 0.), normal)
    self.assertEqual(forecast(waiting, 17., .3, 0.), sim.cautious(waiting, 17., .3, 0.))
    self.assertEqual(forecast(free, 17., .5, 0.), sim.cautious(free, 17., .5, 0.))
    self.assertIsNone(forecast.release)
    forecast(waiting, 17., .3, 0.)
    for _ in range(80):
      self.assertEqual(forecast(free, 17., .3, 0.), (.3, False))
    self.assertEqual(forecast.release, 4)
    self.assertEqual(forecast(free, 17., .3, 0.), normal)
    forecast(waiting, 17., .3, 0.)
    self.assertEqual(forecast(free, 17., .3, 0.), normal)

  def test_stop_and_earlier_bounds_preserved(self):
    for mode in loop.MODES:
      rule = loop.Forecast(mode)
      for line, degraded, speed in ((18., False, .2), (None, False, .2), (None, True, .6), (18., True, .2), (19., False, 3.)):
        item = sim.Item(line, False, False, degraded)
        base, stop = sim.cautious(item, 17.5, speed, .4)
        value, flag = rule(item, 17.5, speed, .4)
        self.assertEqual(stop, flag)
        self.assertLessEqual(value, base)
        if mode == "guard" or (mode == "deep" and not degraded):
          self.assertEqual(value, base)
        if mode == "deep" and degraded:
          self.assertEqual(value, min(-3., base))
        if mode == "creep" and line is not None:
          self.assertEqual(value, base)

  def test_shared_prefix_rejects_other_histories(self):
    saved = SimpleNamespace(t=np.arange(100), sources=["4"]*100, cols={"x": np.zeros(100)})
    current = SimpleNamespace(t=np.arange(100), sources=["4"]*100, cols={"x": np.zeros(100)})
    current.cols["x"][50] = 1e-12
    audit.prefix(current, saved, 50)
    with self.assertRaises(ValueError):
      audit.prefix(current, saved, 51)
    current.sources[0] = "0"
    with self.assertRaises(ValueError):
      audit.prefix(current, saved, 50)

  def test_observer_rejects_missing_controls_and_misalignment(self):
    def sample():
      return SimpleNamespace(t=np.arange(11)/100., sources=["4"]*11, cols={"x": np.ones(11)})

    reference = sample(), ["a", "b", "c", "d"]
    current = sample()
    audit.compare((current, ["a", "b", "c"], None), reference)
    with self.assertRaisesRegex(ValueError, "synthetic inputs"):
      audit.compare((current, ["a", "b"], None), reference)
    current.t[6] += .01
    with self.assertRaises(ValueError):
      audit.prefix(current, reference[0], 11)
    current = sample()
    current.cols["x"] = current.cols["x"][:-1]
    with self.assertRaisesRegex(ValueError, "history for x"):
      audit.prefix(current, reference[0], 11)

  def test_transport_is_not_the_sign_change_time(self):
    for name, params in (("nominal", plant.NOMINAL), ("slow", plant.PESSIMISTIC)):
      car = plant.CorollaPlant(params, 5.)
      c = {"pcm_cmd": np.r_[np.ones(60), -np.ones(60)], "permit_braking": np.ones(120),
           "a_true": np.zeros(120), "v_true": np.zeros(120)}
      for i, value in enumerate(c["pcm_cmd"]):
        c["v_true"][i], c["a_true"][i] = car.v, car.a
        car.step(value, True)
      lag = stages.propagation(name, c, 60, 119)
      self.assertEqual(lag, round(params.brake_delay*100))
      self.assertGreater(int(np.flatnonzero(c["a_true"] < 0.)[0]), 60+lag+1)
      c["permit_braking"][60] = 0.
      with self.assertRaisesRegex(ValueError, "braking permission"):
        stages.propagation(name, c, 60, 119)
      c["permit_braking"][60] = 1.
      c["v_true"][83] += 1e-7
      with self.assertRaises(AssertionError):
        stages.propagation(name, c, 60, 119)

  def test_fixed_challenges(self):
    groups = [(pair, key) for pair in sim.study.PAIRS for key in pcm.challenges(pair)]
    self.assertEqual(len(set(groups)), 8)
    self.assertEqual(sum(n == 0 for _, (n, _, _) in groups), 3)
    self.assertEqual(sum(kind != "still" for _, (_, _, kind) in groups), 2)
