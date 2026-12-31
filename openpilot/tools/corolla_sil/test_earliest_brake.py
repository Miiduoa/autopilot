"""Independent analytic and virtual-plant tests of the offline brake envelope."""
from dataclasses import replace
from unittest.mock import Mock, patch
import unittest

import numpy as np

from openpilot.tools.corolla_sil import sim
from openpilot.tools.corolla_sil.earliest_brake import optimistic
from openpilot.tools.corolla_sil.plant import ACCEL_MIN, CorollaPlant
from openpilot.tools.corolla_sil.recovery_distance import PLANTS, lower_distance


def trajectory(plant: str, speed: float, requests: np.ndarray) -> sim.Result:
  """A sample describes the state before the command at its index takes effect."""
  car = CorollaPlant(PLANTS[plant], v0=speed)
  samples = [(car.x, car.v, car.a)]
  for value in requests:
    car.step(float(value), True)
    samples.append((car.x, car.v, car.a))
  result = Mock(spec=sim.Result)
  result.t = np.arange(len(samples)) / 100.
  result.cols = dict(zip(("x", "v_true", "a_true"), np.asarray(samples).T, strict=True))
  return result


class TestEarliestBrake(unittest.TestCase):
  def test_delay_boundary_and_truncated_end(self):
    for plant, delay in (("nominal", 5), ("slow", 15)):
      trace = trajectory(plant, 10., np.zeros(70))
      x = trace.cols["x"]
      for tick in (0, 70 - delay - 1, 70 - delay, 69, 70):
        curve = optimistic(trace, plant, tick)
        pending = tick + delay
        self.assertEqual(curve.shape, x.shape)
        self.assertFalse(np.shares_memory(curve, x))
        np.testing.assert_array_equal(curve[:pending + 1], x[:pending + 1])
        if pending < 70:
          p = PLANTS[plant]
          first_a = ACCEL_MIN * p.gain * .01 / p.brake_tau
          self.assertAlmostEqual(curve[pending + 1], x[pending] + .1 + .5 * first_a * .01**2, places=12)
          self.assertLess(curve[pending + 1], x[pending + 1])

  def test_stopping_position_includes_pending_travel(self):
    for plant, p in PLANTS.items():
      for request in (-.7, 0., 1.2):
        trace = trajectory(plant, 15., np.full(1000, request))
        c = trace.cols
        # Shift the origin so accidental absolute/relative or bumper offsets fail.
        c["x"] += 4.3
        c0 = {name: arr.copy() for name, arr in c.items()}
        tick = 70
        pending = tick + round(p.brake_delay * 100)
        distance = lower_distance(float(c["v_true"][pending]), float(c["a_true"][pending]), p)
        expected = float(c["x"][pending]) + distance
        curve = optimistic(trace, plant, tick)
        self.assertAlmostEqual(curve[-1], expected, places=10)
        self.assertEqual(curve[-1], curve[-2])
        self.assertTrue(np.all(np.diff(curve) >= 0.))
        for name, original in c0.items():
          np.testing.assert_array_equal(c[name], original)

  def test_mixed_history_vs_actual_plant(self):
    # Both positive and negative requests remain queued at the branch.
    mixed = np.tile([1.2, -.6, -2., 0., .8, 1., -1.], 120)
    for plant in PLANTS:
      trace = trajectory(plant, 12., mixed)
      for tick in (31, 77, 127):
        commands = mixed.copy()
        commands[tick:] = ACCEL_MIN
        strongest = trajectory(plant, 12., commands)
        curve = optimistic(trace, plant, tick)
        np.testing.assert_allclose(curve, strongest.cols["x"], atol=1e-11, rtol=0.)
        self.assertTrue(np.all(curve <= trace.cols["x"] + 1e-11))
        commands[tick:] = -.9
        weaker = trajectory(plant, 12., commands)
        np.testing.assert_array_equal(optimistic(weaker, plant, tick), curve)

  def test_zero_speed_with_residual_deceleration_before_relaunch(self):
    for plant, p in PLANTS.items():
      trace = trajectory(plant, .08, np.r_[np.full(45, -2.), np.full(200, 1.)])
      stop = int(np.flatnonzero(trace.cols["v_true"] == 0.)[0])
      self.assertLess(trace.cols["a_true"][stop], 0.)
      self.assertGreater(trace.cols["x"][-1], trace.cols["x"][stop])
      curve = optimistic(trace, plant, stop - round(p.brake_delay * 100))
      np.testing.assert_array_equal(curve[stop:], np.full(len(curve) - stop, trace.cols["x"][stop]))

  def test_bad_trace_tick_and_model(self):
    trace = trajectory("nominal", 10., np.zeros(20))
    for tick in (-1, 21, 1.5, True):
      self.assertRaises(ValueError, optimistic, trace, "nominal", tick)
    with self.assertRaises(ValueError):
      optimistic(trace, "other", 0)
    for key, value in (("x", -1.), ("v_true", -.01), ("v_true", 61.), ("a_true", -4.), ("a_true", float("nan"))):
      invalid = trajectory("nominal", 10., np.zeros(20))
      invalid.cols[key][5] = value
      with self.assertRaises(ValueError):
        optimistic(invalid, "nominal", 0)
    p = PLANTS["nominal"]
    for model in (replace(p, gas_delay=.1), replace(p, gas_delay=.012, brake_delay=.012), replace(p, brake_tau=.5)):
      with patch.dict(PLANTS, nominal=model), self.assertRaises(ValueError):
        optimistic(trace, "nominal", 0)
    trace.t[5] = .051
    with self.assertRaises(ValueError):
      optimistic(trace, "nominal", 0)
    trace.t = np.arange(21) / 100.
    trace.cols["x"] = np.zeros(20)
    with self.assertRaises(ValueError):
      optimistic(trace, "nominal", 0)
    del trace.cols["x"]
    with self.assertRaises(ValueError):
      optimistic(trace, "nominal", 0)
